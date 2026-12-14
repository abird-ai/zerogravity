# Static HIP kernel identities · 14 Dec 2026

## Change

- Control: [IQ grids and MXFP4](ROCM_GGUF_GRIDS_2026-12-14.md),
  `3902917e`. The release [packed projection](../../../../crates/zerogravity-gpu/src/hip/packed_rows.rs)
  kernel ID scanned 16,978 source bytes per call. Declaring the
  [FNV function](../../../../crates/zerogravity-gpu/src/hip/raw.rs)
  `const fn` permits but does not require constant evaluation.
- Require it with inline `const` at all 14 static hash sites: packed
  projections, ordered FP32 producers, attention, GDN, ordered rows,
  small dense tiles and WMMA. Same bytes, arithmetic, key fields,
  launch geometry and runtime selection. Codebook hash still computed
  once per cold binding. No new cache, synchronization or device work.
- L5 release GPU rlib for the HIP serving build, `objdump -Cd`: 44 HIP
  `KernelMetadata::id` bodies in each arm. FNV offset and prime loads
  each fell from 44 to zero. No integer multiplies left in those
  bodies. This is host work, not faster device instructions.

## Checks

- L5: all 13 private-network `scripts/check.sh` phases passed.
  Focused release tests: 46 passed, 25 ignored. Physical coverage
  below is separate.
- X2: 12 isolated physical tests passed. All 4,864 packed outputs
  bitwise CPU-exact across 16 formats. Ordered FP32 rows and GDN,
  pitched BF16 WMMA, cached GDN and packed RMS/rotary differentials
  passed. Not a fresh BF16 model or performance comparison.
- [Original-model checks](../../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification.rs)
  at 512 and 4096 on both files: 248,320 logits and 42 domains
  bitwise CPU-exact. Includes 32 positions vs 17+15 split, state-only
  prefill, decode, replay, stale refusal and cancellation. At 512 also
  crossed the PV padding boundary. Model reservations returned to zero.
- Healthy retirement and unknown completion passed. Unknown retained the
  original source, 24 handles and 64 MiB fenced; no Ready, commit or
  root change.

## Serving protocol

X2 Radeon 8060S, Linux ROCm 7.2.4. Original Unsloth
[Qwen3.5 0.8B Q4_K_M and Q8_0](CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md),
same config, tokenizer and [engineering prompts](../../../../tools/serve-workloads/README.md).
Identical release options (qualification enabled, no LTO, 16 codegen
units). Authenticated loopback, greedy C1, no prefix cache, fresh server
per file and arm. Elapsed and first nonempty text in seconds; interval
in ms = 1,000 × (elapsed − first) / (output tokens − 1).

- Diagnostic context 2304: control then candidate (Q4_K_M, Q8_0).
  Repeat with candidate first and Q8_0 before Q4_K_M. Both orders:
  cold 21+8 warmup, Short twice, Everyday, Standard. The primary
  control preceded the candidate build; reverse arms ran consecutively.
- Ordinary capacity 512 under the same build: control then candidate,
  Q4_K_M before Q8_0, warmup and two Short requests.
- Compare elapsed time at the HTTP endpoint. No change to precision,
  cache policy, ordinary admission or number of generated tokens.

## Primary · 2304

Control → constant hashes. Launch counts identical.

| File | Input | Output | Elapsed | First text | Interval ms | Forward launches |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | 21 | 8 | 10.525 → 10.420 | 10.312 → 10.222 | 30.425 → 28.341 | 18068 |
| Q4_K_M | 122 | 56 EOS | 2.024 → 1.626 | 1.119 → 0.884 | 16.445 → 13.488 | 100180 |
| Q4_K_M | repeat | 56 EOS | 1.372 → 1.098 | 0.488 → 0.358 | 16.061 → 13.451 | 100180 |
| Q4_K_M | 1016 | 73 EOS | 5.264 → 4.241 | 4.064 → 3.208 | 16.657 → 14.353 | 377330 |
| Q4_K_M | 2042 | 128 | 10.594 → 8.949 | 8.524 → 7.124 | 16.299 → 14.375 | 737509 |
| Q8_0 | 21 | 8 | 9.651 → 9.455 | 9.413 → 9.219 | 34.014 → 33.721 | 17600 |
| Q8_0 | 122 | 128 | 3.700 → 3.424 | 1.342 → 1.242 | 18.562 → 17.184 | 174697 |
| Q8_0 | repeat | 128 | 3.036 → 2.904 | 0.797 → 0.685 | 17.626 → 17.472 | 174697 |
| Q8_0 | 1016 | 117 EOS | 9.251 → 7.996 | 7.124 → 5.905 | 18.331 → 18.022 | 420050 |
| Q8_0 | 2042 | 128 | 17.628 → 14.831 | 15.293 → 12.536 | 18.385 → 18.073 | 728257 |

## Reverse order · 2304

Same columns, still showing control → constant hashes.

| File | Input | Output | Elapsed | First text | Interval ms | Forward launches |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | 21 | 8 | 10.656 → 10.544 | 10.441 → 10.349 | 30.697 → 27.898 | 18068 |
| Q4_K_M | 122 | 56 EOS | 1.912 → 1.615 | 1.010 → 0.871 | 16.397 → 13.524 | 100180 |
| Q4_K_M | repeat | 56 EOS | 1.505 → 1.168 | 0.546 → 0.352 | 17.444 → 14.841 | 100180 |
| Q4_K_M | 1016 | 73 EOS | 5.528 → 4.770 | 4.177 → 3.612 | 18.764 → 16.072 | 377330 |
| Q4_K_M | 2042 | 128 | 11.049 → 9.088 | 8.919 → 7.268 | 16.771 → 14.331 | 737509 |
| Q8_0 | 21 | 8 | 9.281 → 9.226 | 9.042 → 8.996 | 34.130 → 32.829 | 17600 |
| Q8_0 | 122 | 128 | 3.585 → 3.376 | 1.336 → 1.208 | 17.712 → 17.065 | 174697 |
| Q8_0 | repeat | 128 | 3.024 → 2.834 | 0.796 → 0.678 | 17.537 → 16.984 | 174697 |
| Q8_0 | 1016 | 117 EOS | 9.425 → 7.997 | 7.301 → 5.903 | 18.311 → 18.055 | 420050 |
| Q8_0 | 2042 | 128 | 17.035 → 14.886 | 14.513 → 12.588 | 19.859 → 18.092 | 728257 |

Across both orders, Everyday elapsed fell **13.7–19.4% on Q4_K_M**
and **13.6–15.2% on Q8_0**. Standard fell **15.5–17.7%** and
**12.6–15.9%**. Most of the Standard saving was before first text,
particularly on Q8_0. The first Short after warmup still costs more
than its uncached repeat. These are two observations per shape, not
a latency distribution.

## Ordinary capacity · 512

| File | Input | Output | Elapsed | First text | Interval ms | Forward launches |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | 21 | 8 | 10.488 → 10.248 | 10.272 → 10.056 | 30.824 → 27.490 | 17912 |
| Q4_K_M | 122 | 56 EOS | 1.881 → 1.578 | 1.002 → 0.868 | 15.986 → 12.908 | 99436 |
| Q4_K_M | repeat | 56 EOS | 1.355 → 1.041 | 0.467 → 0.332 | 16.135 → 12.894 | 99436 |
| Q8_0 | 21 | 8 | 9.041 → 8.982 | 8.791 → 8.763 | 35.723 → 31.288 | 17444 |
| Q8_0 | 122 | 128 | 3.615 → 3.280 | 1.440 → 1.188 | 17.127 → 16.473 | 173101 |
| Q8_0 | repeat | 128 | 2.990 → 2.796 | 0.792 → 0.667 | 17.306 → 16.768 | 173101 |

## Scope

- All **26/26** pairs, including warmups and repeats: identical prompts,
  usage, finish reasons, text hashes, **2,044/2,044 output IDs**, model
  steps and forward launch counts within each pair. No cached input.
- All 12 serving and 12 physical test processes returned to baseline
  (283,406,336 VRAM bytes, 0% busy, no KFD clients). Not peak usage.
- [Earlier same-file llama.cpp HIP](ROCM_GGUF_ORDERED_F32_2026-12-14.md#same-file-upstream)
  took 0.911 / 1.121 s for Standard. Still well below even time to
  first text here. Different continuations; no new cross-engine run
  or matched-output speed ratio.
