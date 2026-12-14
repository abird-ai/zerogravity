# Causal GGUF prefill · gfx1151 · 14 Dec 2026

Original Qwen3.5 0.8B [Q4_K_M and Q8_0](ROCM_PACKED_ROWS_2026-12-14.md),
same config/tokenizer, X2 Radeon 8060S Wave32. Control `b9c0e0b9` already
uses native packed dots and shares compatible sibling activations.

## Execution

- [Packed prefill](../../../../crates/zerogravity-gpu/src/resident_program/packed_prefill.rs)
  transposes the recorded GGUF state prefix, not the BF16 source template.
  Both variants keep the same typed values, existing projection selector,
  resident service, private proposals and final completion. No second model
  traversal, CUDA request lanes, expanded weights or changed numerical ID.
- Within the serving quantum (up to 32 tokens), one submission handles
  whole eight-position tiles. Each tile issues 186 packed projections,
  not 1,488. Compatible sibling packs also span eight positions. RMS groups,
  adds and gates widen when the original scratch fits. Keep row-local
  temporaries in the original buffers; reuse cross-span storage only after
  the last consumer, including aliases and final readout.
- Two private banks alternate in prompt order. Conv and GDN consume the
  previous position; KV append, masked QK, softmax and value reduction run
  together before the next position reuses storage. Check each proposal
  before overwrite. Block, row and finite failures accumulate in one status.
  Only the last position feeds an optional head. Same owner, readback,
  cancellation, quarantine and single logical commit as before.
- Scalar tail, per-node diagnostics, larger direct session calls, insufficient
  arena/scratch or unsupported projections retain step execution. No retry on
  launch failure. Public GPU GGUF context remains 512 including output.
- Not MMQ. The [GGML-derived row dots](../../../../crates/zerogravity-gpu/src/hip/packed_rows.hip)
  preserve ReferenceV1 Q8_0/Q8_K partners and ordered reductions. Stock
  llama.cpp 1.1.1 `ggml-cuda/mmq.cuh` Q8_1 layouts and `quantize.cu`
  rounding differ. BF16 rocBLAS GEMM cannot take these packed operands.
  Larger shared-weight tiles and explicit alternative arithmetic remain open.

## Qualification

- Isolated release on L5; 14 focused cold, range and activation tests passed.
  On X2, after `[1, 7, 11]`, two consecutive tiles matched every CPU F32
  logit (248,320) and all 42 domains per original. One merged status plus
  logits: 993,284 bytes. Restoring the prefix and splitting 9 + 7 gave the
  same logits, including a state-only tile and one scalar tail (8 bytes of
  status). Queue cancellation, stale prepared root after restore, decode
  and replay checked. Wide capacity is not a full-length prompt test.
- Ordinary 512 capacity: 886,272 additional admitted device bytes per model.
  Two tiles vs split dispatches: 44,274 vs 55,999 (Q4_K_M), 44,202 vs
  55,675 (Q8_0). At 4096 capacity: 36,498 vs 52,507 and 36,426 vs 52,183.
  The split also uses one tile. Scratch fit affects which gates widen;
  neither count is GPU time. No peak-memory measurement.
- Separate synthetic healthy / unknown-completion controls passed. Unknown
  retained 24 handles and the 64 MiB provider envelope, pending and fenced,
  with no Ready, commit or root change. All ten X2 test/server processes
  returned to 283,406,336 VRAM bytes, 0% busy, no KFD clients.
- First runner setup failed before execution (mismatched glibc in `unshare`);
  kept the loader specific to the test binaries. First workspace gate caught
  a missing `cfg(test)` on the shared model test helper. Fixed; all 13
  private-network `scripts/check.sh` phases passed on rerun.

## Serving

Isolated `serve`, ROCm, greedy C1, prefix cache off, same 2304 diagnostic
capacity and 128 output cap. First engineering prompt per profile via
`tools/serve-bench.py` completions; first nonempty text, post-first interval
`(elapsed − first text)/(outputs − 1)`. One fresh process per file/build;
exclude its 21+8 warmup. Candidate first on Q4_K_M, control first on Q8_0.
The measured build precedes a direct-call length guard and a cold plan
identity check; serving chunks already meet both constraints.

| File | In / out | Elapsed s | First text s | Interval ms |
|---|---:|---:|---:|---:|
| Q4_K_M | 122 / 56 EOS | 6.685 → 4.995 | 4.497 → 2.662 | 39.785 → 42.430 |
| Q4_K_M | 1,016 / 73 EOS | 43.407 → 26.572 | 39.905 → 23.446 | 48.643 → 43.423 |
| Q4_K_M | 2,042 / 128 | 92.770 → 61.842 | 86.137 → 55.860 | 52.229 → 47.097 |
| Q8_0 | 122 / 128 | 10.489 → 8.366 | 4.975 → 3.026 | 43.419 → 42.054 |
| Q8_0 | 1,016 / 117 EOS | 50.468 → 33.599 | 44.793 → 27.696 | 48.921 → 50.883 |
| Q8_0 | 2,042 / 128 | 96.976 → 67.712 | 90.013 → 60.765 | 54.827 → 54.703 |

- 8/8 pairs including warmups: 646/646 IDs, prompt and text hashes,
  usage and finish matched within each file. One pair per cell, not
  a distribution. Elapsed fell 33–39% at 1K and 30–33% at 2K.
- Trade-offs: cold warmup elapsed grew 30.19 → 37.63 s (Q4_K_M)
  and 30.37 → 37.84 s (Q8_0). Post-first intervals rose on Q4_K_M
  Short and Q8_0 Everyday. No general decode speedup claimed.
- Around 90% of Standard still elapsed before first text. Next: profile
  attention/KV staging, GDN and checks. No new upstream comparison;
  the [previous same-file HIP measurements](ROCM_AFFINE_K_2026-12-14.md)
  remain far faster in llama.cpp, often with different continuations.
