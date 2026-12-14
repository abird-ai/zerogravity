# IQ grids and MXFP4 on gfx1151 · 14 Dec 2026

X2 Radeon 8060S, Linux HIP, ROCm 7.2.4. **Local execution diagnostic**,
not a published checkpoint, quality evaluation or full-model speedup
attributable to one format.

## Source

- L5: verified the [original Qwen3.5 0.8B Q8_0](CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md)
  before and after. Original tokenizer and config. llama.cpp 1.1.1
  `llama-imatrix` on CPU, four threads, one 128-token chunk from the
  first 1K engineering prompt (186 entries). `llama-quantize` with
  `--allow-requantize --imatrix`, Q8_0 base and eight `--tensor-type`
  overrides for `blk.N.ffn_up.weight`, 1,024 columns × 3,584 rows.
- Layers 5–12 respectively: IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S,
  IQ2_S, IQ1_M, MXFP4. Remaining 179 Q8_0 including the tied embedding
  and output; 133 F32. Only one matrix per new format. 790,282,464 bytes;
  SHA-256 `c8bc0b7813bb85d10e9dfb041ab39f6fbe1a45e0c46187a5feeba1ba9fa7b4d3`.

## Implementation

- [Packed rows](../../../../crates/zerogravity-gpu/src/hip/packed_rows.hip):
  GGML `ggml-cuda/vecdotq.cuh` grid indexing, signs and HIP byte
  permutations. Keep the [CPU](../../../../crates/zerogravity-cpu/src/source/quantization.rs)
  ReferenceV1 activation and accumulation order, not stock MMVQ.
- IQ × signed Q8_K: interleaved four-code products, odd subscales,
  and integer dot per lane before FMA. IQ1_S reduces the signed
  activation correction as integers before one FMA per block;
  IQ1_M keeps eight chains and reconstructs its split F16 scale.
  Apply the eighths after reduction. IQ2 and IQ3_XXS apply their
  factors only after the lane sum. IQ3_S needs no final factor.
- MXFP4 × Q8_0: odd 17-byte stride, E8M0 half-scale and doubled E2M1
  values. Join even/odd FMA chains before reduction, then apply any
  odd tail as one scaled integer dot. No external scale.
- [Specialization](../../../../crates/zerogravity-gpu/src/hip/packed_rows.rs):
  compile one entry with its [codec table](../../../../crates/zerogravity-artifacts/src/codecs/iq.rs)
  in device constants (at most 16 KiB). Include the table hash,
  format, stride, column count and common source in kernel identity.
  Same seven checked bindings, original packed bytes, prepared scales,
  four-column prefill and one-column decode. No expanded weight cache
  or extra allocation owner. Refuse without the native path.

## Checks

- All 13 private-network `scripts/check.sh` phases passed on L5.
  Physical X2 tests ran separately.
- L5 isolated release: 55 focused tests passed (15 ignored) including
  split-scale and E8M0 nonfinite refusals. Separate metadata test:
  980,570,616 bytes at 512 with logits, including 870,507,612 source
  and factors. Packed arena adds 1,900,544 bytes. Not peak VRAM.
- Five X2 physical tests passed. [Packed differential](../../../../crates/zerogravity-gpu/src/hip/packed_rows/tests.rs):
  16 inputs × 19 outputs × 16 native formats = 4,864 bitwise CPU
  matches, odd three-block strides, zero status and alias refusal.
- [Model and ownership](../../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification.rs):
  187 projections, 374 independent statuses, 1,829 handle checks,
  748 malformed binding refusals. All 248,320 logits and 42 state
  domains bitwise CPU-exact at capacities 512 and 4096. Nonzero prefix,
  32 together vs 17+15 split, state-only prefill, decode, restore,
  replay, stale refusal and cancellation. Together/split dispatches
  9,249/15,994 and 9,273/16,234 respectively. At 512, a 16+8 readout
  crossed the PV padding boundary. Not a 4096-token prompt.
- Model reservations retired to zero. Separate healthy control retired.
  Unknown completion fenced the source, 24 handles and 64 MiB pending,
  without Ready, commit or root change.

## Serving

Same-file uncached greedy C1, first engineering prompt per
[workload](../../../../tools/serve-workloads/README.md), diagnostic context
2304. One request per row after a 21+8 cold warmup. Elapsed and first
nonempty text in seconds. Interval = (elapsed − first) / (outputs − 1).

| Input | HIP output | Elapsed | First | Interval ms | CPU elapsed | llama.cpp HIP output | Elapsed | First |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 122 | 128 | 3.646 | 1.333 | 18.216 | 16.831 | 98 EOS | 0.618 | 0.029 |
| 1,016 | 128 | 9.972 | 7.458 | 19.799 | 104.446 | 128 | 0.920 | 0.114 |
| 2,042 | 128 | 17.675 | 15.125 | 20.078 | 262.798 | 128 | 1.048 | 0.214 |

- HIP and CPU ReferenceV1 agreed on 4/4 prompts, usage, finish reasons,
  text hashes and **392/392 output IDs** including warmup. HIP forward
  dispatches after warmup: 176,615 / 433,554 / 731,855.
- HIP warmup 11.588 s. At ordinary capacity 512 using the qualification
  build: warmup 11.402 s, uncached Short 3.521 then 2.980 s (first text
  1.309 then 0.769 s). All 264 IDs matched the 2304 requests.
- llama.cpp HIP 1.1.1: context 2304, F32 KV, flash attention off,
  no prompt cache, four CPU threads. Separate scheduler diagnostics
  placed 187/187 weight matmuls on ROCm0, including all eight targets.
  Faster on every prompt, but different text on all three (66, 53
  and 1 matching initial IDs). No matching generic Qwen GGUF loader
  in the installed vLLM 0.33.0.

## Device placement

Separate rocprofv3 trace at 2304: Short 122+1 returned ID 760, matching
the first served token. Seven 16-position tiles, one eight-position tile
and two scalar positions. **Ten native launches of each new format**,
1,781 Q8_0 launches including the final readout. No CPU grid fallback.

| Kernel group | Records | Summed ms |
|---|---:|---:|
| IQ1_S / IQ1_M | 10 / 10 | 0.467 / 0.619 |
| IQ2_XXS / IQ2_XS / IQ2_S | 10 each | 0.729 / 0.556 / 0.515 |
| IQ3_XXS / IQ3_S | 10 each | 0.499 / 0.503 |
| MXFP4 | 10 | 0.769 |
| Q8_0 | 1,781 | 372.859 |
| RMS | 961 | 38.848 |
| All kernels | 38,261 | 489.777 |

37,296 forward dispatches plus 965 runtime copies. Single trace, not
endpoint latency or a format ranking. Signal 15 during intentional
shutdown finalized the CSV. All 11 X2 processes returned to 283,406,336
VRAM bytes, 0% busy and no KFD clients.

Release disassembly of `packed_rows::Kernel::id` still shows a byte loop
over the common 16,978-byte source; the table hash is already prepared.
Measure constant evaluation separately rather than attributing this
host work to the projection kernels.
