# Qwen3.5 0.8B — resident HIP GGUF, 14 Dec 2026

## Scope

- X2 Linux, PCI `0000:c6:00.0`, gfx1151 wave32, ROCm 7.2.4. Release
  builds on L5, LTO off, 16 codegen units. Only interpreter/RPATH adapted
  on X2. Private user/network namespaces, loopback, one job at a time.
- [Published Q8_0 and original sidecars](CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md):
  SHA-256 `0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c`,
  187 Q8_0 and 133 F32. Mixed `model.gguf`
  `57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf`:
  186 Q4_0, one Q8_0 embedding/tied head, 133 F32. Verified both GGUFs,
  original tokenizer and config before each run. No conversion.
- [Local serving example](../../../../docs/OPENAI.md#start-a-local-server).
  One worker, one active request, 4096 MiB provider, 6144 MiB each
  device and host. Raw greedy streamed completions, natural EOS, no
  prefix cache. Device activation codes and projections, original
  resident state and selected-token feedback. No CPU inference fallback.
  Not the original BF16 paged path, ordinary GPU `run`, or Q4_K_M.

## What changed

- `a3bb8b66`: the typed Linux HIP server with `hip-kernel_gfx1151` joins CUDA's
  two-launch dynamic activation preparation. Keep block and row status
  merges, source reduction, lease and completion boundaries. No change
  to other CUDA selectors. No retry on capability/binding failure.
- Carry the requested context through source validation, planning, model
  limits and the worker. Ordinary GPU GGUF stays at 512; output cap 512.
  Only Linux HIP with `zerogravity-gpu/qualification` admits 768–4096
  by 256 (value padding, exact softmax reciprocal through 4096).
  Device, source and full physical admission still required.
  Reuse bounded batch copies and finite checks for single-row KV planes
  over 1,000,000 words. Count each chunk; never omit the tail.
- `31979299`: `--enable-error-details` no longer forces local GGUF into canonical
  parsing. Unauthenticated diagnostics still refused. The wide comparison
  used a fresh bearer key on loopback. An initial observer timeout of 720 s
  exceeded its wire bound before any request; reran with 600 s.

## Numerical and ownership checks

- `hip_all_codecs_b1_b2_b4_b8_exact_original_preparation`: all 272
  cases, 1,483,608 intermediate words exact vs staged preparation, four
  codecs, B1/2/4/8 including nonfinite status. No roots published. This
  does not qualify HIP multi-row model execution.
- `physical_hip_gguf_wide_state`, `ZEROGRAVITY_TEST_GGUF` per source,
  adjacent config. With 4096-token buffers, 248,320 logits each at
  prefill `[1,7,11]`, decode `[17]` and replay matched Rust ReferenceV1
  bit for bit, as did all 42 committed domains after decode and replay.
  Queued/acquired cancellation, stale Ready rejection after restore and
  final unfenced zero reservation passed. Not a 4096-token prompt.
- Separate `physical_hip_gfx1151_healthy` and `_unknown` tiny-source
  probes: sibling, pressure, abandonment, restore, foreign refusal,
  final zero; submitted unknown kept 24 handles and a fenced 64 MiB
  envelope, no Ready or root change, until process retirement.
- Standalone `hip-source,qualification` build and final physical
  `qwen-source-qualification,hardware-abort-probe` release tests. Each
  ignored test ran alone. An immediate driver check after the first
  activation run caught delayed release. Bounded drain and repeat:
  every process returned to 274,460,672 bytes, idle, no KFD clients.
- Initial L5 private-network `scripts/check.sh`: all 13 phases passed,
  including the CLI parser regression. Separate ordinary HIP router
  refusal, qualification capacity/geometry and tied-head preflight
  tests passed. An earlier run stopped during GPU checks to narrow
  the admission policy; only the full rerun counts.

## HTTP comparisons before the rounding fix

First engineering prompt of each [workload](../../../../tools/serve-workloads/README.md),
C1, max 128 outputs (Standard manifest cap 256 reduced to 128 in
all arms). Warmed with `Hi` and two `The capital of France is` completions.
Cold first call includes compilation; excluded. Staged → fused. Seconds
for client elapsed and TTFT, ms for mean post-first-token interval
`(elapsed − TTFT)/(outputs − 1)`; delivered output tokens/s includes prefill.

| Format | Prompt / delivered | Elapsed | TTFT | Interval | Delivered/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed Q4_0 | 122 / 128 | 10.900 → 10.001 | 4.977 → 4.514 | 47.04 → 43.21 | 11.74 → 12.80 |
| Q8_0 | 122 / 128 | 11.923 → 10.572 | 5.364 → 4.777 | 50.17 → 46.16 | 10.74 → 12.11 |
| Q8_0 | 1016 / 117 EOS | 61.082 → 54.461 | 53.616 → 48.150 | 64.36 → 54.40 | 1.92 → 2.15 |
| Q8_0 | 2042 / 128 | 118.380 → 109.174 | 110.272 → 101.622 | 63.84 → 59.47 | 1.08 → 1.17 |
| Mixed Q4_0 | 1016 / 128 | 56.442 → 51.602 | 49.197 → 44.811 | 57.05 → 53.48 | 2.27 → 2.48 |
| Mixed Q4_0 | 2042 / 128 | 113.240 → 103.902 | 104.878 → 96.648 | 65.84 → 57.12 | 1.13 → 1.23 |

Short: medians of three requests at capacity 512 against `a5df4674`.
818/818 generated IDs including warmups matched the staged GPU and CPU
controls (reuse the CPU Short per repeat). Per model, 780 model steps,
418 forward calls, 4,290,009 → 3,562,564 forward kernel dispatches.

Everyday and Standard: capacity 2304, one pair per workload and source,
`178c8cd4` plus the same wide implementation with only HIP fusion disabled
for control. Fused Q8_0 then mixed, staged in reverse. Measurements
precede the qualification-only admission guard and equivalent counter
refactor; not timings for a shipping wide-context CLI. No legacy 512 vs
2304 timing comparison. Wide allocations cost memory: sampled loaded
VRAM after requests, including baseline, about 1.48 → 1.66 GB mixed and
1.75 → 1.94 GB Q8_0 at 512 → 2304. Not peak memory.

551/551 generated IDs, prompt hashes, text hashes and finish reasons
matched staged vs fused, including warmups. Verified model-token steps,
zero failed GPU quanta and zero cached input. Standard: 2169 model steps
and 13,131,969 → 11,114,159 forward dispatches per model. The gain is
specific to activation preparation, not a claim of competitive throughput.

**Initial mismatch:** nine of ten requests matched ReferenceV1 CPU
including both Everyday requests and mixed Q4_0 Standard. Q8_0 Standard
diverges at output 64 (one-based; GPU 513, CPU 1902) after 2042 prompt
tokens and 63 common IDs. 64 of 128 generated IDs differ. X2 CPU using
the same executable matched all 128 L5 CPU IDs. Both HIP arms agree,
so fusion does not explain the difference. No tolerance change.

## Recurrent-state diagnosis

- Same X2 process, shared model and one tokenized input: Standard prompt
  SHA-256 `4ddaad487a8bf8754fa2d1cbedcc1e15d0981e545757731ccc4e1f8adba40735`,
  followed by the 63 common generated IDs. Compare CPU ReferenceV1
  and HIP at 32-token boundaries. First unequal state at length 608.
  Restore the equal length-576 snapshots and advance one token at a time.
- Length 587 matched. At 588 (input ID 10708), all 248,320 logits and
  477 layer observations still matched. One state word differed:
  recurrent layer 8, head 9, flat index 150751. Decay and all 32 lanes
  of the preceding dot agree in CPU reconstruction. For the update
  `k.mul_add(delta, decayed)`, operands in FP32 bits were `bbbcfe87`,
  `bc11ad28`, `be674e13`. The widened sum `bfcce81430000000` lands
  exactly halfway between two FP32 values. Casting it back gives
  `be6740a2` (old GPU); one fused rounding gives `be6740a1` (CPU).
- Use the shared exact `source_arithmetic::fused` for both recurrent
  dot lanes and the state update. No change to the reduction tree, gain,
  scale or reference profile. The operand regression runs against the
  actual scalar body with and without simulated denormal flushing.
  No general exactness claim for other operators using widened arithmetic.
- Corrected paired run: `diagnostic-gdn-trace` and GPU `qualification`,
  shared original Q8_0, capacity 2304. Compared at intervals of at most
  32 inputs through the prompt, explicitly at lengths 587/588, then after
  each forced token. All 129 sampled positions exact: 32,033,280 FP32
  logits, 61,533 layer observations, 5,418 state-domain comparisons.
  64/64 greedy decisions matched. At length 2105, both chose 1902
  (20.010067) over 513 (19.99993). Final reservation zero, no fence,
  idle baseline restored. Not an every-prefill-token comparison.
- Corrected release tests: 13 cold, geometry, activation and arithmetic
  tests passed; ignored physical cases run separately on X2.
  Final L5 private-network `scripts/check.sh` passed
  all 13 phases, 03:17–03:27 Singapore. This is separate from the hosted
  release at `178c8cd4`, which predates the inference changes.

## Corrected C1 serving

Same requests with the `becbd065` rounding fix and fused HIP. L5 built
the CLI with `cpu,hip,model-qwen35,serve,acquisition` and the GPU
`qualification` feature, no defaults. Used the local example with
per-request metrics, authenticated error details and a 600 s response
timeout. Short at 512: three repeats per source, medians. Everyday and
Standard at 2304: one request each. These are **not** staged vs fused
pairs.

| Format | Prompt / delivered | Elapsed s | TTFT s | Interval ms | Delivered/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed Q4_0 | 122 / 128 | 9.893 | 4.397 | 42.71 | 12.94 |
| Q8_0 | 122 / 128 | 10.674 | 4.826 | 44.77 | 11.99 |
| Q8_0 | 1016 / 117 EOS | 53.936 | 47.398 | 56.36 | 2.17 |
| Q8_0 | 2042 / 128 | 108.157 | 100.687 | 58.82 | 1.18 |
| Mixed Q4_0 | 1016 / 128 | 51.918 | 45.339 | 51.80 | 2.47 |
| Mixed Q4_0 | 2042 / 128 | 103.499 | 95.894 | 59.88 | 1.24 |

- ReferenceV1 matched all 22 responses including warmups: generated IDs
  (551/551 wide, 818/818 Short series), output hashes, input/output
  counts and finish reasons. Same CPU Short control per repeat. No cached
  inputs or failed GPU quanta. Q8_0 Standard now matches all 128 IDs.
- Model steps / forward kernel dispatches per request: Short 249 /
  1,137,239, Everyday Q8_0 1133 / 5,478,395 and mixed 1143 / 5,530,145,
  Standard 2169 / 11,114,159 on both. EOS requires the final model step.
- Repeated both real-source 4096-capacity state tests and both synthetic
  healthy/unknown probes after correction. Same exact results and
  ownership as above, including the unknown fence. All four servers and
  four physical test processes retired separately to the idle baseline,
  no KFD clients.

## Independent aligned CPU control

L5 llama.cpp 1.1.1 Haswell CPU, four threads, F32 K/V, Flash Attention
off, capacity 2304, one token per decode. The original Q8_0 tokenizer
matched all 2042 prompt IDs with special tokens parsed, no added BOS.
Feed that same prompt and the first 63 ReferenceV1 IDs. Read all 248,320
logits at 587, 588 and every length 2042–2105.

- ReferenceV1 vs llama.cpp: top-1 matched at 587/588 and 62/64 Standard
  decisions. At 27 and 64, llama.cpp chose 25325 and 513 vs ReferenceV1
  21873 and 1902. At 64 llama.cpp scores 513 at 19.994064 and 1902 at
  19.955027. This isn't evidence for the old double-rounded update:
  the independent comparison already differs before input 588.
- [Full-vocabulary metrics](../../../../tools/model-correctness/accuracy.py)
  across the 64 decisions: mean KL(llama.cpp ‖ ReferenceV1) 0.00111802,
  maximum 0.00364081; mean logit RMS error 0.0698086, largest absolute
  error 0.456318. Mean NLL 0.746590 vs 0.745221 on ReferenceV1's own
  chosen IDs, not held-out targets. No corpus or threshold claim.
- Changing only the Rust CPU session to the existing
  [`GgufSoftplus::Log1p` schedule](CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#matched-ggml-arithmetic)
  recovered **16,389,120/16,389,120** identical FP32 words across all 66
  vocabularies, including decisions 27 and 64. This isolates the CPU
  reference difference from the HIP FMA defect. No change to ReferenceV1,
  CLI defaults or checkpoint compatibility. Not a HIP Log1p comparison.

## Independent HIP serving comparison

X2 llama.cpp HIP 1.1.1, `llama-server` raw streaming `/completion`,
temperature 0, no prompt reuse (`cache_n=0`), slot 2304, same first
prompts and cap 128. Reverse-order repeat with verbose logging confirmed
25/25 layers on ROCm0, F32 K/V and Flash Attention off. Identical IDs
between llama.cpp runs. First run elapsed and TTFT below. Common
prefixes against corrected ZeroGravity match those against the
initial fused traces. No time scaling.

| Format | Input | Reported output / reason | Elapsed s | TTFT s | Common ID prefix vs HIP |
| --- | ---: | --- | ---: | ---: | ---: |
| Q8_0 | 1016 | 62 EOS | 0.539 | 0.145 | 24 |
| Q8_0 | 2042 | 128 EOS | 1.082 | 0.225 | 26 |
| Mixed Q4_0 | 1016 | 128 limit | 0.803 | 0.132 | 3 |
| Mixed Q4_0 | 2042 | 128 limit | 0.931 | 0.212 | 23 |

France matched 12/12 IDs per file. Longer free traces differ and
llama.cpp reports predicted tokens including EOS. Different GPU math,
HTTP endpoints and delivered work: orientation only. ZeroGravity is
much slower, especially prefill. No matched vLLM GGUF route or Gufo
comparison. No CUDA, C8 or general quality claim.
