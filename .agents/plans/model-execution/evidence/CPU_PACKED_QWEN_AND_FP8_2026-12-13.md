# Packed GGUF inference and scaled FP8 CPU projections — 13 Dec 2026

L5 Ryzen 7 5800H, Linux x86-64. **Accept the packed GGUF CPU selector
for the measured route.** FP8 is an explicit source-bound weight-only
operator, not a new CLI model/backend. No download, conversion or
implicit precision change.

## Available originals and scope

Read the actual GGUF tensor directories and SHA256 on L5:

| Qwen3.5 GGUF | F32 | Q4_0 | Q4_1 | Q8_0 | Q6_K |
|---|---:|---:|---:|---:|---:|
| 0.8B | 133 | 186 | 0 | 1 | 0 |
| 2B | 176 | 136 | 3 | 17 | 3 |

- `target/models/qwen35-0.8b/model.gguf`:
  `57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf`.
  Q8_0 token embedding/tied head.
- `target/models/qwen35-2b/model.gguf`:
  `91c102fc9a86de80e427057ee938e1e34fcaf3bba956b7296e252406e05f36f6`.
  Includes Q8_0 SSM output, Q4_1 down projection and Q6_K embedding.
- No dedicated Q8 or trained FP8 checkpoint located in the inspected
  L5, X2 or A1 validation inputs. A1 reachable via configured route.
  No device run for this change. These GGUFs are not the BF16 HIP
  controls; no original-vs-quantized quality or vendor parity claim.

## GGUF: original packed rows, original arithmetic

Runtime x86-64 AVX2 + FMA + F16C selection; portable source path
otherwise. Unchanged dynamic Q8_0/Q8_1 activations. Direct little-endian
blocks; no weight repack or dequantized copy. Q4_0 with row count
divisible by eight keeps its single integer block sum before FMA.
Other Q4_0, Q4_1 and Q8_0 retain four-product lanes and source-order
reduction. Separate Q4_1 offset. Split signed Q8 weights into low
seven bits minus high bit, widening before subtraction; no saturating
pair loss at −128. No changes to Q6_K or the Q4_K projection refusal.

**Matched CPU forward**, portable implementation vs SIMD. Same
`zerogravity-model-qwen35 --features cpu` release build settings,
private-network harness, four Rayon threads. Serial A/B/B/A, both
models each pass. Fresh CPU session, token 11 then greedy feedback
for eight forwards (first included; no EOS loop or re-tokenization).
Time only `QwenDenseCpu::forward`, not loading, comparisons or IO.

| Model | Portable medians ms (A1 / A2) | Packed medians ms (B1 / B2) | Pooled median ms (16 each) |
|---|---:|---:|---:|
| 0.8B | 184.029 / 176.518 | 91.084 / 92.281 | 181.311 → 91.373 |
| 2B | 414.544 / 414.947 | 266.347 / 266.459 | 414.544 → 266.347 |

- Byte-identical all 248320 F32 logits every step and all 42 final
  state domains on both models, both orders. Shared host, not a
  dedicated latency lab. An earlier unpaired development run under
  concurrent compilation was slower and unsuitable for comparison.
  Short CPU decode only; no long-prefill, serving, GPU or individual
  scheme speedup inferred.
- Real-model `common_root_authority_preserves_snapshot_draft_and_rewind_semantics`
  passed both sources: prefill, private draft, invalid token rollback,
  restore, stale commit refusal, foreign state refusal and reset.
- CPU source tests 24, artifact codecs 9 and core encoding 3 passed,
  including odd rows, signed extremes, subnormal scales and both
  reduction schedules. CPU cache-feature all-target Clippy passed.
- Final L5 `scripts/check.sh` under `native-gpu.py --require-private-network`
  passed all 13 phases (19:29:45–20:02:29 Singapore), including
  the packed and FP8 tests. No physical quantized GPU qualification.

## FP8: explicit E4M3FN × F32

- SafeTensors `F8_E4M3` raw plane, not FNUZ or E5M2. 256-entry
  decode table checked against the existing PyTorch CPU
  `c10::Float8_e4m3fn` header for every code; finite F32 bits
  including −0 exact, both NaNs by category. Not an INT8 alias.
- `zerogravity_cpu::source::fp8::BlockScaledE4M3::bind` borrows
  [output,input] codes and positive finite F32 `weight_scale_inv`
  from one bound source. Exact ceil-divided 128×128 grid. Multiply
  each decoded weight by its block scale, then ordered F32 FMA with
  the corresponding input. Parallel rows, runtime x86-64 FMA where
  available, no full matrix expansion. Raw generic projection and
  reference dequantization refuse unpaired codes.
- Authenticated synthetic 129×129 SafeTensors shard, four different
  scales, both partial axes, invalid codes, scales, input and
  missing-scale use checked. No trained FP8 source, W8A8 activation,
  model admission, GPU implementation or FP8 throughput claim.
  Next: authorized exact models, model-specific configuration,
  independent reference and full logits/state/physical qualification.
