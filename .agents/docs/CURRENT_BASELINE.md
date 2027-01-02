# Current performance baseline

Reconciled 2 January 2027. Native HIP prefix baseline: H8g
direct export screen vs H8f `9c8046eb`.
This is the measured-result entrance, not a second handoff or priority
queue. See the [current handoff](CURRENT_HANDOFF.md) and
[full plan](../plans/FULL_IMPLEMENTATION_PLAN.md).

## Where performance stands

**[Speed differences by workload](#speed-differences-by-workload)** ·
[40-cell execution matrix](../plans/model-execution/TODO.md#qwen-execution-matrix).
As of 1 January: 40 ordinary routes, 29 with a populated 16K+ history,
37 with some upstream comparison, none qualified across the full workload
range. These are different measures, not percentages of overall completion.

- [27B CPU GGUF](#qwen38-27b-cpu): Q8_0 was faster than llama.cpp at
  C1 1K and 2K +32 in both storage-bound orders with identical text.
  Q4 closed most of the gap but still trailed; both IQ files lost.
- [27B and Qwen4 ROCm GGUF](#large-gguf-serving-on-x2): Q8, Q4, IQ2 and
  IQ1 lost at C1 1K and 2K +32. First text accounts for most of the gap:
  190.65 of 196.24 s on [27B Q8 at 16K](#qwen38-27b-hip-extended-histories)
  and 22.57 of 26.78 s on [routed Q8 at 2K](#qwen4-35b-a3b-rocm).
- [Qwen4 Q4 ROCm](#qwen4-35b-a3b-rocm): batching expert projections,
  pooled keys and attention cut 1K/2K +32 from 96/257 to 46/79 s,
  then resident turns to 30/46 s and shared window uploads and half
  bands to 17/26 s. Same replies as llama.cpp (1.77/2.56 s). Separate
  [weight placement](#hip-window-weight-placement)
  comparison at 2,082+8: 1,723 → 367 s.
- [31 Dec Q1_0 CPU](#cpu-one-bit-and-vector-readout): both 2B C1 lengths
  and 0.8B at 2K beat llama.cpp on elapsed time in both orders; 0.8B at
  1K split. Identical text, still slower post-first. [Other small GGUF
  comparisons](#same-file-gguf-serving-on-x2) lost on CPU and HIP.
  Keep these separate from BF16.
- [29 Dec 0.8B and 2B, C1/C8](#four-model-comparison-scope):
  both single-request paths led in throughput at 2K and 8K. At 1K
  0.8B trailed and 2B nearly tied. At 8K:128, C8 throughput led by
  52.0% (0.8B) and 30.6% (2B). At 1K, 27B trailed by 3.9% at C1
  (default vLLM) and 2.4% at C8 (tuned vLLM).
- [29 Dec 2B C8](#unpadded-decode): native HIP led fresh vLLM in raw
  throughput and P95 completion latency on all four 1K/2K cells in both
  orders. Auto passed 3/8 length guards. Explicit Reference64 passed all
  four forward comparisons but not the reversed 2K:256 comparison.
  P95 first text still trailed on 1K.
- [11 Dec original BF16, X2 ROCm vs vLLM](../plans/model-execution/evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md#read-the-crossed-axes):
  Qwen3.5 2B native raw throughput led at 2K and 8K and trailed at 1K
  on the uncached Medium prompts. This held at one and eight concurrent
  requests (C1/C8) with 128- and 256-token output caps. The gains did not
  extend to every TTFT or model. The 0.8B C8 loss predates direct-paged
  prefill; use the 29 Dec measurements for the current implementation.
- [Quantized ROCm](#resident-gguf-on-x2): prefill remains substantially
  slower than llama.cpp HIP on the measured originals. Different
  continuations limit the comparison. [CPU GGUF](#packed-gguf-cpu-forward)
  gained from grouped attention; later bit-exact replay did not retime
  the engines.
- [Qwen4 CPU](#qwen4-35b-a3b-cpu): Q4 led fresh llama.cpp on first
  text and elapsed at 1K and 2K +32, not decode. Different replies,
  one pair per length. IQ1 still lost through 8K. SDK pressure
  and release checks are not benchmarks. No matched vLLM results for
  these GGUFs or [dynamic FP8](#dynamic-fp8-cpu-diagnostic).

## Speed differences by workload

X2 through 2 January. Latest comparable runs **per workload**, not one
build rerun on the full matrix. C = simultaneous requests. Use the linked
measurements for raw rates, first text, post-first delivery, stream gaps,
memory, stop reasons, profiles and placement. A speed lead does not imply
identical replies, quality, or sustained capacity.

### Original BF16 vs vLLM

**ROCm** · measured ZG output tok/s relative to vLLM 0.33.0, positive
favors ZG. Natural stops; compare only when every lane passes the length
guard. A pass can still have different output counts. `×` = guard failed,
`–` = no comparable run. [C1, C8 and 27B](#four-model-comparison-scope) ·
[2B C8 and Reference64](#unpadded-decode).

| Model · C | 1K:128 | 1K:256 | 2K:64 | 2K:128 | 2K:256 | 8K:64 | 8K:128 | 8K:256 | 16K:256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B · 1 | −1.1% | – | – | +19.6% | – | – | +77.4% | – | × |
| 0.8B · 8 | +23.4% | +27.0% | – | × | +43.2% | – | +52.0% | × | +26.1% |
| 2B · 1 | +0.3% | – | – | +11.9% | – | – | +46.1% | – | × |
| 2B · 8 | × | +10.4%¹ | – | +21.0–22.5% | × | – | +30.6% | × | × |
| 27B · 1 | −3.9% | – | – | −4.9% | – | −16.7% | – | – | – |
| 27B · 8 | −2.4% | – | −4.1% | – | – | – | – | – | – |

¹ Reverse only. Auto passed 3/8 short 2B C8 comparisons. Explicit
Reference64 forward led by 17.5%, 17.1%, 21.7%, 26.6% at 1K:128,
1K:256, 2K:128, 2K:256; reversed 2K:256 failed. Do not substitute this
for Auto. The 27B 8K:128 and 16K:32 controls did not finish. Small C1
first text still trailed at 1K and 2K. No original Qwen4 provider.

**CPU** · vLLM 0.24.0 elapsed advantage, ×. Distinct 32+8 warmup, fresh
server, one wave. Each stream verified against a separate finite-logprob
control. C1 by run order, C2 P95 across separately timed launches. +64
except 2B 8K +32 (excluded +64 finish mismatch). [Short](#original-bf16-cpu-serving-on-x2) ·
[long](#extended-original-bf16-cpu-serving) · [C2 and newer ZG timings](#indexed-cpu-readout-and-peer-prefill).

| Model | C1 1K | C1 2K | C1 8K | C1 16K | C2 1K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 3.50–3.75 | 2.98–3.83 | 9.03–9.74 | 14.13–14.85 | 3.74–5.84 |
| 2B | 1.55–3.25 | 3.37 | 5.70–8.24 | 11.19–12.38 | 3.88–4.59 |

Later ZG-only C1 runs cut 16K to 187–191 / 252 s respectively, vs
17.8–18.7 / 26.8–29.0 s for the fresh controls. Different launch pattern,
not a fresh pair. No fitting 27B CPU or compatible Qwen4 CPU control.

### GGUF vs llama.cpp

**Completion time factors, ×.** Plain numbers = how many times as long ZG
needed as llama.cpp 1.1.1. **ZG** = reversed, how many times as long
llama.cpp needed. Ranges span paired orders where repeated. `→` gives
**later ZG-only** timing relative to the previous control range, not a new
head-to-head; it spans all combinations of the newer and control times.
No ratio on mismatched work. CPU and HIP are separate comparisons.

At C1 1K/2K, the 20 GGUF files × two backends × two lengths below
produced **7 ZG leads, 1 split, 72 llama.cpp leads** in the latest
head-to-heads. Some have only one order. This counts exact files, not
the 40 configuration families, and excludes later standalone reruns.

**Qwen3.5**, C1 +64, 1,033 / 2,063 inputs. [Q8/Q4](#same-file-gguf-serving-on-x2) ·
[follow-up](#follow-up-same-file-serving) · [IQ2/Q2](#two-bit-same-file-serving) ·
[IQ1/Q1](#one-bit-same-file-serving) · [Q1 rerun](#cpu-one-bit-and-vector-readout) ·
[HIP tiles](#hip-dense-attention-tiles) · [shared prompt work](#shared-prompt-work). IQ2 = UD-IQ2_XXS, Q2 =
UD-Q2_K_XL, IQ1 = IQ1_M, Q1 = Q1_0. Do not pool variants.

| Model · file | CPU 1K | CPU 2K | HIP 1K | HIP 2K |
| --- | ---: | ---: | ---: | ---: |
| 0.8B Q8 | 1.48–1.71 → 1.06–1.21 | 1.78–1.91 → 1.15–1.26 | 9.32–9.80 → 8.39–8.77 | 13.70–13.78 → 11.23–11.51 |
| 0.8B Q4 | 1.24–1.40 | 1.23–1.41 | 9.50–9.71 → 6.13–6.23 | 12.39–12.68 → 4.66–4.72 |
| 0.8B IQ2 | 2.94–3.01 → 1.73–1.79 | 2.95–3.54 → 1.57–1.91 | 9.10–9.15 → 6.81–6.95 | 11.44–11.69 → 7.85–8.07 |
| 0.8B Q2 | 1.79–2.00 → 1.61–1.89 | 2.07–2.35 → 1.80–2.05 | 8.68–8.70 | 10.77–11.25 |
| 0.8B IQ1 | 2.80–2.89 → 2.18–2.44 | 3.00–3.08 → 2.39–2.43 | 9.69–9.79 | 11.99–12.20 |
| 0.8B Q1 | split¹ | **ZG 1.03–1.07** | 9.38–9.58 | 12.08–12.33 |
| 2B Q8 | 1.26–1.33 → 1.11–1.14 | 1.27–1.42 → 1.07–1.16 | 4.66–6.08 → 2.23–2.86 | 8.38–8.54 → 3.13–3.16 |
| 2B Q4 | 1.64–1.76 → 1.15–1.20 | 1.68–1.74 → 1.12–1.17 | 7.50–7.81 → 6.90–7.18 | 10.71–10.74 → 9.22–9.54 |
| 2B IQ2 | 4.01–4.12 → 2.35–2.48 | 4.46–4.63 → 2.49–2.60 | 6.86–6.97 | 9.30–9.33 |
| 2B Q2 | 2.23–2.52 → 1.91–2.24 | 2.75–2.81 → 2.47–2.51 | 6.06–6.16 | 7.89–8.11 |
| 2B IQ1 | 3.23–3.56 → 2.43–2.73 | 3.79–3.81 → 2.84–2.87 | 6.67–7.20 | 8.77–8.80 |
| 2B Q1 | **ZG 1.19–1.22** | **ZG 1.23–1.24** | 7.71–8.01 | 10.63–10.66 |

¹ ZG elapsed −0.7% then +8.5%. On the earlier **different** 1,028 /
2,048 population, 0.8B Q4 CPU trailed by 1.52–1.62× / 1.95–2.07×,
HIP by 11.31–12.53× / 14.46–16.57×. Exclude unequal cap-128 stops.

**Large models**, C1 +32. [27B CPU](#qwen38-27b-cpu) · [27B HIP](#qwen38-27b-rocm) ·
[Qwen4 CPU](#qwen4-35b-a3b-cpu) · [Qwen4 HIP](#qwen4-35b-a3b-rocm).
27B 1,033 / 2,063 inputs, Qwen4 1,025 / 2,055 raw IDs. 27B CPU Q8 was
storage-bound, not resident; builds and budgets differed between orders.
Qwen4 HIP is hybrid, with lazy CPU-mapped embeddings on llama.cpp.

| Model · file | CPU 1K | CPU 2K | HIP 1K | HIP 2K |
| --- | ---: | ---: | ---: | ---: |
| 27B Q8 | **ZG 2.27–2.45** | **ZG 2.17–2.26** | 6.24–6.27 → 2.60 | 8.10–8.13 → 2.94 |
| 27B Q4 | 3.26 → 1.004 | 4.25 → 1.05 | 5.69–5.87 → 2.40–2.49 | 6.84–7.50 → 2.28–2.51 |
| 27B IQ2 | 4.89–4.90 → 1.55 | 5.49–5.54 → 1.57 | 6.23–6.25 → 2.90–2.91 | 6.94–6.95 → 2.37 |
| 27B IQ1 | 4.65–4.74 → 1.49 | 5.08–5.18 → 1.52 | 6.44–6.47 → 3.01 | 7.01–7.04 → 2.33–2.34 |
| 35B-A3B Q8 | 2.18 → 1.90–1.91 | 1.46 → 1.32 | 87.31–91.18 → 8.97 | 148.77–156.67 → 9.24 |
| 35B-A3B Q4 | **ZG 1.39** | **ZG 1.40** | 25.76 → 9.39 | 30.95 → 10.09 |
| 35B-A3B IQ2 | 9.50–10.53 → 6.31–6.95 | 10.16–10.44 → 6.96–7.36 | 97.37–99.00 | 164.58–167.39 |
| 35B-A3B IQ1 | 11.48–11.77 → 3.76–3.94 | 10.86–11.90 → 3.47–3.53 | 83.89–96.13 → 8.75–10.02 | 159.65–164.35 → 9.63–9.90 |

**Longer C1** · [27B Q4/Q8 CPU](#qwen38-27b-windowed-cpu-extended-histories) ·
[27B IQ1](#qwen38-27b-iq1-extended-histories) ·
[other 27B HIP](#qwen38-27b-hip-extended-histories) ·
[Qwen4 CPU](#iq1-cpu-concurrency-and-longer-histories). One pair per 27B
file and length where complete. Both orders on Qwen4 CPU. All complete
pairs trailed. Exclude the interrupted Q8 CPU control.

| Model · file · backend · output | 8K | 16K |
| --- | ---: | ---: |
| 27B Q4 CPU +32 | 1.59 → 1.25 | 1.63 |
| 27B IQ1 CPU +32 | 5.45 → 1.62 | 5.19 → 1.84 |
| 27B Q8 HIP +32 | 11.65 → 4.13 | 13.16 → 4.91 |
| 27B Q4 HIP +32 | 8.19 | 9.24 |
| 27B IQ2 HIP +32 | 8.00 | 9.10 |
| 27B IQ1 HIP +32 | 9.66 → 8.26–8.38 | 23.49 → 9.16–9.22 |
| 35B-A3B IQ1 CPU +64 | 8.56–9.10 → ~3.3 | 8.40–8.78 |

**1K concurrency**, P95 elapsed factors, not saturation. [0.8B Q4](#same-file-gguf-serving-on-x2)
uses the earlier 2,048-position sweep; [Qwen4 IQ1](#iq1-cpu-concurrency-and-longer-histories)
uses 3,072 positions per slot. Later Qwen4 C6–8 P95 gaps were 19–22 s. All trailed.

| File · output | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B Q4 CPU +64 | 1.72–1.81 | 1.97–2.09 | 2.03–2.06 | 2.26 | 2.08–2.23 | 2.25–2.26 | 2.15–2.37 | 2.34–2.36 |
| 0.8B Q4 HIP +64 | 10.65–11.37 | 14.56–15.48 | 15.83–16.53 | 16.02–16.74 | 17.99–18.09 | 18.19–18.54 | 18.65–19.30 | 17.84–17.90 |
| 35B-A3B IQ1 CPU +32 | 11.48–11.77 → 7.91–8.46 | 14.68 → 7.32–7.94 | 16.49 → 8.05–8.14 | 8.96 | 8.32 | 8.95 | 7.80 | 8.09 |

## 2B C8 BF16 on X2

Qwen3.5 2B `15852e8c`, all 12 files of the original managed source
verified before each launch. X2 gfx1151, ROCm 7.2.4. A1 release
`qwen35-hip,serve`, native arithmetic. The binary's glibc 2.42 could
not load the X2 runtime (`libm` needs 2.44). Invoking the loader
directly served but broke compiler-only HIPRTC child re-exec via
`/proc/self/exe`. For the repeat, set the Nix 2.44 interpreter and
library search path on an A1 scratch copy, preserving `.text`. No
host configuration or primary build change.

[Medium shared](../../tools/serve-workloads/README.md), uncached, greedy
raw completions, natural EOS. Context 18,432, active 8. Native 24 GiB
device budget. vLLM 0.33.0 BF16, language only, memory fraction 0.25 of
96 GiB (target, not a hard limit: observed 25.04 GiB above idle). One
distinct eight-token warmup before each eight-request wave. Single pass
in 1024:128, 2048:128, 1024:256, 2048:256 order. Not a repeated
optimization A/B or a numerical equivalence test.

Two owned vLLM starts timed out before readiness (108/112 s during
compilation and kernel warmup). Forced teardown of those groups; KFD
emptied and VRAM returned to 272,351,232 bytes after delayed release.
With AOT and Triton caches warm, vLLM started in 32.17 s. It reported
F32 norm casts to BF16 and Triton paged attention fallback. Original
source identity does not imply identical provider arithmetic.

### Before recovery

29 Dec · packaged native / vLLM. All 32 prompts, input counts and caps
matched by request ID. Rates are actual reported output per offered
second. Post-first: median service time after first text divided by
remaining tokens per request, not physical ITL.

| Input:cap | Output | P95 first text s | Raw tok/s | Post-first ms/token | Length guard |
|---|---:|---:|---:|---:|---|
| 1024:128 | 940 / 940 | 1.921 / 1.862 | 113.29 / 152.62 | 50.19 / 34.10 | fail: 98 / 75 |
| 2048:128 | 1016 / 1006 | 3.819 / 3.795 | 110.69 / 114.62 | 42.29 / 50.34 | pass |
| 1024:256 | 1234 / 1237 | 2.070 / 1.826 | 92.71 / 147.78 | 51.18 / 32.76 | fail: 98 / 75 |
| 2048:256 | 1545 / 1511 | 3.877 / 3.839 | 96.12 / 118.81 | 50.27 / 43.35 | fail: 223 / 156 |

- Only 2048:128 passed the per-request bound `max(2, 20% of longer)`.
  Estimated equal-total throughput ratio 0.962 there. Across providers
  only 3/32 texts and 31/32 finish reasons agreed. No general speed ratio.
- Native launch order: direct loader, then successful vLLM after both
  timeouts, then packaged repeat. Native output counts and stops agreed
  on all 32. **Delivered text changed for `1024-128-3` and `1024-128-7`**
  (both at cap). Do not assume deterministic replay. The first pass gave
  113.11 / 110.96 / 93.27 / 96.48 tok/s in run order. Investigate cohort
  scheduling and arithmetic before attributing the post-first gap to a
  kernel. The older 2K C8 lead did not reproduce here.
- All three measured lifetimes exited 0, workers retired, VRAM restored
  and KFD empty. No fault-injection or scaled GGUF GPU claim.

### Catalogue recovery

The rebuilt 7.2.4 no longer matched either arithmetic fingerprint. The
safe stock fallback was real, not a change in model or delivered work.
Comparing the two gfx1151 catalogues by name: identical solution records
apart from indices, identical GPU instructions and matching order within
each batch kind (392 BBS rows each). Pointer and strided families exchanged
positions. Explicit nonbatched IDs moved by 526. Use the corresponding
three solutions only on the authenticated build. FP32 NN/NT/TN also
matched after reindexing. Unknown builds and override settings stay stock.

Instrumented control `ed682c35` → recovered, same X2 runtime and workload,
per-token observations on both. All 40 requests matched by ID, prompt,
input usage, cap, generated IDs, text and finish. Zero failed GPU quanta
or cohort admission refusals. Both processes exited 0 and returned to
idle VRAM and empty KFD. Single waves in order, not a confidence interval.

| Input:cap | Output | Forward dispatches | Raw tok/s | Gain | Post-first ms/token |
|---|---:|---:|---:|---:|---:|
| 1024:128 | 940 | 123030 → 89699 | 113.00 → 154.25 | 36.5% | 50.24 → 33.91 |
| 1024:128 repeat | 940 | 123030 → 89699 | 113.10 → 153.71 | 35.9% | 50.07 → 33.98 |
| 1024:256 | 1234 | 202079 → 143227 | 93.75 → 132.76 | 41.6% | 50.77 → 34.11 |
| 2048:128 | 1016 | 115002 → 88611 | 110.09 → 135.17 | 22.8% | 42.24 → 29.53 |
| 2048:256 | 1545 | 223524 → 161838 | 96.51 → 130.09 | 34.8% | 49.97 → 33.97 |

On both the recovered and logging-enabled stock paths, the original 2B
singleton matched the prior [state/logit witness](../plans/model-execution/evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-qualified-cold-full-k-selection)
through two decode steps, including greedy bits, compact feedback and
withheld publication. C2/4/8 mixed 31/47 frontiers matched aligned peers.
Reference64 C1/2/4/8 matched all domains and logits at 2048 + 1.
Cold prefix leader/follower cancellation, scope isolation and pressure
passed (four waits, two hits, exact survivors and zero occupied pages).
All four test processes returned to 272,351,232 bytes and empty KFD,
three after a brief driver release delay.

The two earlier text changes did not reproduce in the instrumented waves,
even with different tail assignments. Not a proof of determinism. On
1024:256, median commit spacing by number of requests still generating
at that output ordinal was 26.3 ms at eight, 66.6 at seven, 45.3 at six,
44.7 at five and 23.4 at four. Seven survivors still required 4+2+1
independent passes at this point.

Ordinary repeat without token tracing, same order as before recovery.
All 32 texts, usage, stops and dispatch totals matched the recovered
traces. Exit 0, idle VRAM, empty KFD. Rates varied between launches;
these are separate measured waves, not a tracing cost estimate. Reused
29 Dec vLLM results above, not a fresh interleaved comparison.

| Input:cap | Native before → after tok/s | Gain | P95 first text s | Post-first ms/token | Earlier vLLM tok/s |
|---|---:|---:|---:|---:|---:|
| 1024:128 | 113.29 → 137.57 | 21.4% | 1.971 | 38.26 | 152.62 |
| 2048:128 | 110.69 → 124.72 | 12.7% | 3.837 | 34.03 | 114.62 |
| 1024:256 | 92.71 → 118.44 | 27.7% | 2.000 | 38.83 | 147.78 |
| 2048:256 | 96.12 → 116.60 | 21.3% | 3.843 | 38.98 | 118.81 |

Only 2048:128 cleared the earlier cross-provider length guard. Its raw
lead returned. No all-workload lead or consistent first-text gain.

### Unpadded decode

Same 2B source, X2, release, serving limits, uncached Medium waves and
warmup as above. Compared to `e70999c0`, the native worker handles 3/5/6/7
survivors directly. No fabricated rows, change in arithmetic policy or
prefill widening. At 1K:256, seven survivors took 25.9 ms median between
commits, down from ~67 ms across 4+2+1. On the equal-ID trace, forward
dispatches fell 143,227 → 109,394. This is measured delivery spacing,
not isolated kernel time.

Ordinary reported output tok/s. First native candidate, then old native
control, vLLM forward and reverse in one warm process, native reverse in
a fresh process. Last column: estimated equal-total native/vLLM ratios
by order, not observed speedups. Identical prompt bytes, input token
counts (1,005–1,044 or 2,017–2,063) and caps; greedy output may differ.

| Input:cap | Old | Auto F / R | vLLM F / R | Output Auto vs vLLM F / R | Length guard F / R | Estimated F / R |
|---|---:|---:|---:|---:|---|---:|
| 1024:128 | 151.08 | 180.58 / 179.64 | 153.92 / 153.65 | 944:953 / 940:940 | fail / fail | 1.177 / 1.169 |
| 2048:128 | 136.75 | 142.02 / 140.85 | 115.98 / 116.36 | 1016:1024 / 1016:1021 | pass / pass | 1.229 / 1.213 |
| 1024:256 | 130.90 | 163.66 / 163.27 | 147.14 / 147.86 | 1236:1224 / 1227:1237 | fail / pass | 1.110 / 1.106 |
| 2048:256 | 129.36 | 151.23 / 154.03 | 117.69 / 116.78 | 1545:1463 / 1545:1473 | fail / fail | 1.260 / 1.297 |

Auto P95 completion fell vs vLLM in all eight comparisons, e.g. 1K:256
7.55/7.51 vs 8.32/8.36 s. P95 first text at 1K:128 and 1K:256 still
cost 58–88 ms more; both 2K cells led. Do not report a workload ratio
where a lane failed the length guard (98 vs 75 or 223 vs 156).

**Replay.** Auto's first 1K trace differed from control on two texts per
cap. First divergence for request 7 was output index 2 at width eight,
before any survivor group. On 1K:256 request 1 also changed at index 54
at width eight. On 1K:128 request 4 changed at index 97 after regrouping.
An independent candidate repeat matched control on every 1K output ID;
both 2K traces matched on the first run.

The 1K traces have 17 fused state-only batches covering 126 rows:
15 × 8, then 4+2 for the six prompts longer than 1,024. Reconstructing
that last full chunk from session order, **only requests crossing the
4+2 split changed**: 4 and 7 at cap 128, 1 and 7 at cap 256. Neither
membership nor IDs changed on repeat. Reference64 changed membership
(3 and 7, then 3 and 8) without changing IDs. The traces alone do not
show prefill state.

**Forced split, 29 Dec.** Replayed the original eight 2B prompts on X2
with identical C8 prefill through 960. At 960 → 1,024 grouped requests
`[1,2,3,4] + [7,8]`, then swapped 7 with 4 or 1 in separate replays,
then repeated the original. Fixed true-length tails and full-width greedy
decode with committed device feedback. Compared all 42 state domains per
request at both boundaries and greedy ID/max bits through output index 2.

- Auto matched at 960. At 1,024 **only the two requests switching width**
  differed: 35/42 domains for 4 and 7, 36/42 for 1. First changed slots
  by kind: KV 3, recurrent 4, convolution 5 (4 for request 1).
- Request 7 kept IDs `760, 13340` and their max bits, then chose `47957`
  at width-two prefill vs `72401` at width four under either swap. The
  original split repeated exactly. This reproduces the third-token change
  before any partial decode; it does not identify an individual operator.
- Explicit Reference64 was exact across both swaps and repeat, including
  `72401` for request 7. Both test processes returned all page and vector
  leases and exited 0; VRAM restored, KFD empty. No default policy change.

**Explicit `--projection-arithmetic reference64`.** Separate warmed
native process, same workload. One ordinary forward pass against the two
vLLM passes above. All four forward comparisons met the length bound;
reversed 2048:256 missed (157 vs 125). Not a default change.

| Input:cap | Output | Raw tok/s | P95 first / complete s | Forward raw lead | Estimated F / R |
|---|---:|---:|---:|---:|---:|
| 1024:128 | 940 | 180.82 | 1.861 / 5.196 | 17.5% | 1.180 / 1.177 |
| 2048:128 | 1000 | 141.13 | 3.597 / 7.082 | 21.7% | 1.229 / 1.224 |
| 1024:256 | 1245 | 172.37 | 1.879 / 7.220 | 17.1% | 1.167 / 1.164 |
| 2048:256 | 1455 | 149.03 | 3.592 / 9.761 | 26.6% | 1.268 / 1.281 |

All 32 Reference64 texts repeated between wire and ordinary waves. Against
`e70999c0` with Reference64 and tracing on both, all 4,640 output IDs,
texts and stops matched. Throughput in table order rose 31.0%, 11.5%,
34.0%, 35.4%. Only 5/32 texts matched vLLM forward. No cross-provider
numerical or quality claim.

**Physical differential.** At each width 2–8, mixed 31/47 frontiers
matched independently replayed power-of-two controls through two decode
steps: all state domains, full logits, greedy ID/max bits, compact feedback,
foreign packet and withheld/reordered publication. Singleton matched the
historical witness. Reference64 at 2048 + 1 matched C1/2/4/8. Cold prefix
leader and follower cancellation, scope isolation and pressure passed
(four waits, two hits, exact survivors, zero occupied pages).
All measured workers exited 0, groups gone, VRAM back to 272,351,232
bytes, KFD empty. vLLM reported norm casts, attention fallback, Triton
JIT and a shutdown semaphore cleanup warning.

## Four-model comparison scope

29 Dec · `b8f6db0e`, X2 gfx1151, native ROCm 7.2.4 and optimized
vLLM 0.33.0. [Workload policy](../../tools/serve-workloads/README.md):
uncached greedy raw completions, natural EOS. Prepare eight prompts per
model with its own tokenizer. Use the first three serially for small-model
C1, all eight concurrently for C8. Distinct eight-token warmup per cell.
At 1K/2K/8K/16K, measured input bounds across the eight prompts were
1,005–1,044 / 2,017–2,063 / 8,177–8,251 / 16,120–16,405. Both small
models rendered identical prompt and warmup bytes. Context 18,432,
24 GiB native device allowance or 0.25 vLLM target, not a hard vLLM cap.

**Single request (C1).** One warmed pass per provider, native Auto then
vLLM. Entries are ZeroGravity / vLLM. Post-first is median service time
per additional reported token after first text, not kernel ITL. Estimated
ratios contract the longer **total** at observed post-first rates. Only
report a measured throughput ratio when every request passes the length
guard. No cross-provider numerical equivalence implied.

| Model | Input:cap | Output | Raw tok/s | P95 first s | P95 complete s | Post-first ms | Estimated ratio | Guard |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 0.8B | 1024:128 | 384/366 | 83.98/84.95 | 0.166/0.099 | 1.527/1.504 | 10.71/11.06 | 0.984 | pass |
| 0.8B | 2048:128 | 349/350 | 74.19/62.02 | 0.309/0.261 | 1.688/2.041 | 10.99/14.04 | 1.197 | pass |
| 0.8B | 8192:128 | 384/384 | 39.77/22.42 | 1.620/1.805 | 3.238/5.743 | 12.74/31.01 | 1.774 | pass |
| 0.8B | 16384:256 | 594/625 | 24.41/13.50 | 4.828/4.355 | 9.039/17.972 | 17.03/53.59 | 1.835 | fail: 124/167 |
| 2B | 1024:128 | 326/330 | 42.98/42.86 | 0.224/0.173 | 2.919/2.967 | 21.45/22.01 | 1.004 | pass |
| 2B | 2048:128 | 360/358 | 40.05/35.79 | 0.430/0.388 | 3.156/3.545 | 21.64/24.97 | 1.118 | pass |
| 2B | 8192:128 | 325/320 | 23.20/15.88 | 2.127/2.304 | 5.124/7.642 | 23.94/41.95 | 1.450 | pass |
| 2B | 16384:256 | 408/478 | 14.41/10.28 | 5.918/5.333 | 9.822/16.968 | 26.24/64.40 | 1.483 | fail: 135/183 |

Each model completed 12/12 per arm. Two 0.8B texts and one 2B text
matched vLLM. At 1K, 0.8B trailed by 1.1% and 2B was within 0.3%.
Both led in throughput at 2K and on every listed latency and throughput
measure at 8K. At 16K both missed the length guard and lost first text.
The first vLLM starts exceeded 123 s during JIT warmup on both models;
owned groups forcibly retired, VRAM restored and KFD empty. Measured
readiness was 9.53/29.18 s (0.8B) and 11.18/32.93 s (2B). All four
measured processes exited 0. VRAM returned to 274,448,384 bytes; KFD empty.

**0.8B C8.** Same settings. All 48 Medium requests per arm completed,
two exact text matches. Both P95 first text and P95 completion were lower
for native on all six. On the four length-comparable cells native delivered
23–52% more reported tokens/s. One pass in the order below; no attribution
of the change since 11 Dec to any one optimization.

| Input:cap | Output | Raw tok/s | P95 first s | P95 complete s | Post-first ms | Estimated ratio | Guard |
|---|---:|---:|---:|---:|---:|---:|---|
| 1024:128 | 1000/1006 | 315.59/255.78 | 1.179/1.341 | 3.166/3.929 | 15.65/20.38 | 1.236 | pass |
| 2048:128 | 1024/986 | 229.05/161.82 | 2.320/2.899 | 4.468/6.092 | 17.12/29.57 | 1.388 | fail: 128/90 |
| 1024:256 | 1704/1685 | 341.98/269.33 | 1.188/1.343 | 4.980/6.253 | 15.42/20.42 | 1.267 | pass |
| 2048:256 | 1906/1845 | 285.77/199.54 | 2.432/2.835 | 6.668/9.243 | 16.73/29.33 | 1.415 | pass |
| 8192:128 | 1024/1015 | 58.35/38.40 | 14.447/19.615 | 17.548/26.429 | 25.26/103.59 | 1.509 | pass |
| 8192:256 | 1895/1865 | 94.05/60.01 | 14.369/17.479 | 20.147/31.073 | 23.10/81.74 | 1.549 | fail: 256/200 |
| 16384:256 | 1889/1937 | 37.18/29.49 | 42.453/42.407 | 50.796/65.671 | 33.18/180.40 | 1.281 | pass |

Long ran separately, ready in 10.64/30.04 s. All eight requests per arm
completed, no identical texts. P95 first text trailed by 46 ms, but P95
completion led by 14.88 s and reported throughput by 26.1%.
Medium readiness 11.51/30.52 s. Initial vLLM graph/JIT warmup exceeded
123 s; owned group forcibly retired before the cached run. vLLM logged
norm casts and Triton attention fallback. No equal-arithmetic claim.

**2B C8 at 8K and 16K.** Same settings, Auto then vLLM. All 24 requests
completed on each provider. One identical text at 8K, none at 16K.
Long ran separately, ready in 13.57/31.87 s. P95 first text trailed by
1.98 s. Completion was 12.85 s earlier with different outputs; three
requests missed the length guard, so no measured throughput ratio.

| Input:cap | Output | Raw tok/s | P95 first s | P95 complete s | Post-first ms | Estimated ratio | Guard |
|---|---:|---:|---:|---:|---:|---:|---|
| 8192:128 | 959/960 | 40.72/31.17 | 19.053/22.245 | 23.543/30.790 | 36.60/136.20 | 1.307 | pass |
| 8192:256 | 1506/1528 | 55.87/40.29 | 18.829/22.313 | 26.954/37.921 | 34.02/89.38 | 1.396 | fail: 130/185, 256/145 |
| 16384:256 | 1800/1758 | 28.61/23.20 | 51.724/49.740 | 62.920/75.767 | 45.40/192.09 | 1.209 | fail: 256/179, 213/157, 191/256 |

Both Long pairs used the [comparator](../../tools/serve-workloads/README.md#compare)
warmup helper: 16,394 input tokens and eight output tokens per warmup,
130,791 input across each measured wave. Across both small-model C8
tables all measured providers exited 0. No native admission refusals or
failed quanta. VRAM returned to 274,448,384 bytes and KFD was empty.

**Qwen3.8 27B.** Original BF16 `1d4bf0f2`, all 31 managed files
verified, including the 18 shards. Its own tokenizer, raw workload
inputs, one request at C1 or a full eight at C8. At 1K/2K, context
2,560 and native host limit 16 GiB. Native 75 GiB device budget,
vLLM target 0.78125 throughout.
Native C1 used contiguous R128 (58,015,994,548 model bytes at 1K/2K,
59,771,048,628 at 8K); C8 used paged R64, 62,752,092,832 bytes at 1K/2K.
All kept 53,786,705,920 weight bytes resident. One pass per cell, not a
confidence interval.

| Concurrency | Input:cap | Output | Raw tok/s | P95 first s | P95 complete s | Post-first ms | Guard |
|---|---|---:|---:|---:|---:|---:|---|
| C1 | 1024:128 | 128/128 | 3.540/3.684 | 3.530/2.204 | 36.154/34.726 | 256.88/256.08 | pass |
| C8 | 1024:128 | 1024/1024 | 17.969/18.412 | 21.307/17.957 | 56.981/55.602 | 280.90/347.07 | pass |
| C1 | 2048:128 | 128/128 | 3.170/3.334 | 6.947/4.406 | 40.377/38.382 | 263.23/267.53 | pass |
| C8 | 2048:64 | 512/512 | 8.805/9.179 | 40.155/35.853 | 58.147/55.761 | 292.62/516.52 | pass |
| C1 | 8192:64 | 64/64 | 1.266/1.520 | 30.660/20.927 | 50.564/42.101 | 315.95/336.09 | pass |

1K C1: same 1,033 input tokens and length stop; different text. First text
accounted for 1.33 s of the 1.43 s completion deficit. Native ready in
43.29 s; two vLLM cold attempts hit the 123 s readiness bound during
profiling and graph capture. Cached optimized vLLM was ready in 80.22 s.

1K C8: fresh native control vs optimized vLLM with
`--max-num-batched-tokens 4096` (C1 kept the default 8,192).
Same prompts, 8,216 input tokens,
eight length stops per arm, three identical texts. Readiness 43.08/83.17 s.
The smaller vLLM ceiling reduced initial profiling from 12.34 to 6.22 s
with cached graphs, fitting the 165 s process limit. vLLM logged a Triton
JIT during inference. Native trailed by 3.35 s to first text and by 1.38 s
to completion, despite lower median post-first cost. No native admission
refusals or failed quanta.

Excluded C8 attempts: native previously delivered 18.02 tok/s (56.820 s),
but default vLLM exceeded readiness once, completed only 0/8 and 1/8
on two starts, then skipped a wave with insufficient time. No default C8
ratio. The first 4,096 start also hit readiness at 132 s after graph
compilation. The four 1K cold readiness timeouts across C1/C8 required
forced retirement of owned groups. All other 1K processes exited 0. Endpoints
closed, groups gone, VRAM back to 274,448,384 bytes and KFD empty,
including interrupted runs.

**27B Standard and beyond.** Same engine, fresh processes. At C1
Standard both read 2,063 tokens and stopped on length, with different
text. Readiness 41.02/75.23 s. Native trailed by 4.9% in throughput;
2.54 s later first text outweighed slightly faster subsequent generation.

Standard C8 used the same 4,096 vLLM batch ceiling as 1K C8 and a
separate 1,027:8 warmup. Readiness 42.90/81.31 s. Both processed
16,367 input tokens and eight length stops. Five identical texts.
Native trailed by 4.1% in throughput and 4.30 s to P95 first text,
recovering 1.92 s of the gap by P95 completion. No native admission
refusals, discarded ready cohorts or failed quanta.

At 8K C1 both used context 9,216 and a separate 1,027-token warmup
with eight outputs. Native host limit 20 GiB. Same 8,197-token prompt
at both caps. At 64, readiness 39.89/83.34 s. Both returned identical
text and stopped on length. Native trailed by 16.7% in throughput;
first text cost 9.73 s more, completion 8.46 s more.

At 128, native finished in 70.955 s (first 30.712 s, 1.804 tok/s).
**No vLLM ratio:** one 132 s readiness timeout and two incomplete
streams after 102.75/86.64 s startup. Neither reported final usage
within the process limit. The first two owned groups required forced
retirement; the third logged an engine error during shutdown and exited
0. Across Standard and 8K, all completed runs exited 0, endpoints
closed, groups gone, VRAM back to 274,448,384 bytes and KFD empty.

At Long C1, the first native start refused 22,671,772,444 bytes at
20 GiB host preflight. At 22 GiB, context 18,432, same GPU budget and
1,027:8 warmup, contiguous R128 admitted 62,201,123,508 model bytes.
Ready in 44.82 s. Actual 16,386 input and 32 output tokens, length stop:
72.174 s first text, 389.66 ms post-first, 84.253 s total (0.380 tok/s).
Optimized vLLM with a 4,096 batch ceiling compiled the graph but missed
132 s readiness. **No ratio.** Owned group forcibly retired. All three
attempts closed endpoints and groups; VRAM restored and KFD empty.
These results precede the wider-region change; no timing claim for it.

**Qwen4 35B-A3B — earlier private CPU measurements.** X2, [split Q4/Q8 GGUFs](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-snapshots)
with the original tokenizer. One release run each, in that order, eight
Rayon threads, 4 GiB host budget, streamed GGML prefill. First 512 raw
IDs of the engineering excerpt starting after five paragraphs; verified
identical prompt bytes and round trip. No warmup or page-cache control.

| Source | Open s | First text s | Complete s | Output |
|---|---:|---:|---:|---:|
| UD-Q4_K_XL | 25.793 | 52.439 | 67.937 | 8 |
| UD-Q8_K_XL | 41.729 | 77.575 | 105.009 | 8 |

Request times exclude open. Same eight greedy IDs and text, both length
stops at frontier 519. Both returned to the 107,318-byte worker reservation;
VRAM unchanged and KFD empty. Not Standard, a quality test, HIP serving
or a vLLM comparison. The [public loader](../plans/model-execution/TODO.md#qwen-execution-matrix)
now accepts the indexed original as well as split `qwen4exp` GGUF.
X2 registration recheck, 30 Dec: installed vLLM 0.33.0+rocm72 registers
`Qwen4ExpForConditionalGeneration`, not the original's
`Qwen4MoeForConditionalGeneration`. Transformers 5.20.2 has `qwen4_exp`,
not `qwen4_moe_text`. No matched original provider established. The HIP
llama.cpp 1.1.1 plugin is installed separately from the default server.
These are installation checks, not launches or placement results.

## Original BF16 CPU serving on X2

31 Dec · [reader and state reuse](../plans/model-execution/TODO.md#execution-foundations)
vs `c56a7e84` and nixpkgs vLLM CPU 0.24.0. Managed originals `d7c7bf56…`
(0.8B) and `88606494…` (2B); same files and tokenizer, greedy raw
`/v1/completions` SSE, no prefix cache. One worker/slot, 3,072 context,
16 threads. ZG host limit 4/6 GiB. vLLM’s own `CpuPlatform` selected
by its plugin entry point (no `+cpu` suffix), 16 physical cores, eager
BF16, language only, CPU_ATTN, 1 GiB KV space, 2,048 batch tokens.
Not identical arithmetic or enforced host budgets. RSS below is maximum
child RSS, **not** the sum of vLLM’s multiprocess resident memory.

**Fresh server only.** A 1,027+8 warmup before the long request led to
repeated token zero (`!`); asking for log probabilities exposed NaN on
both models. With 32+8 then 1,033+12, a subsequent short request also
failed on 0.8B. Do not count these as completions or infer the cause.
Instead, each server took the same distinct 32+8 warmup and **one**
measured request, first of eight Medium prompts capped at 64. The vLLM
warmup and timed text matched separate nonstreaming controls with finite
log probabilities for every token. No sustained vLLM result.

Prior ZG, new ZG, vLLM, then reverse. All requests completed +64 at
`length`; identical prior/new text, different from vLLM in every cell.
**New ZG / vLLM**; the prior elapsed column is ZG only. First text includes
prefill and service; post-first is remaining elapsed / 63, not kernel time.

| Size · inputs | Prior elapsed s | Output tok/s | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.8B · 1,033 | 9.58–9.62 | 7.2–7.5 / 26.3–27.0 | 6.62–7.05 / 0.46–0.66 | 8.49–8.90 / 2.37–2.43 | 29.2–29.7 / 28.1–30.4 | 33 / 33 | 2,452 / 4,547 |
| 0.8B · 2,063 | 18.17–18.30 | 3.86–3.87 / 11.5–14.8 | 14.39–14.49 / 2.21–2.58 | 16.53–16.58 / 4.33–5.55 | 33.1–34.0 / 33.7–47.2 | 37 / 38–39 | 2,633 / 4,710 |
| 2B · 1,033 | 15.21–15.23 | 4.6–4.7 / 7.3–15.0 | 10.36–10.55 / 0.78–1.57 | 13.61–13.89 / 4.27–8.80 | 51.7–53.0 / 55.4–114.8 | 57–60 / 88–247 | 4,995 / 8,278 |
| 2B · 2,063 | 27.80–28.05 | 2.50–2.55 / 8.4–8.6 | 21.48–22.11 / 2.65–3.74 | 25.10–25.62 / 7.44–7.59 | 55.6–57.6 / 61.1–76.0 | 58–63 / 62–95 | 5,551 / 8,273 |

Every ZG elapsed time fell (7.5–11.4% paired), chiefly before first
text. Some post-first times rose vs prior (2B at 2,063: 54.5–55.4 →
55.6–57.6 ms/token). Still lost every cell to vLLM despite faster 2B
post-first delivery. Two orders, not confidence intervals. No prefix hits,
clean worker shutdown and no incremental VRAM or KFD clients.

### Extended original BF16 CPU serving

X2, `0b8bea5f`, 17,408 context, 9.75–10.5 GiB ZG host. Same vLLM CPU
settings, separate fresh 32+8 warmup per timed request. Two observations
each, ZG first then vLLM first. Independent finite-logprob controls
reproduced each vLLM warmup and response. No prefix hits. ZG / vLLM:

| Size · input + output | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | Output tok/s | Max child RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B · 8,197+64 | 74.5–75.3 / 6.6–7.1 | 81.3–81.8 / 8.4–9.0 | 102–107 / 28–30 | 113 / 33–40 | 0.78–0.79 / 7.1–7.6 | 3,042–3,717 / 4,679–4,711 |
| 0.8B · 16,386+64 | 249.3–249.8 / 13.6–15.6 | 263.7–264.3 / 17.8–18.7 | 228–231 / 34–80 | 234–237 / 41–66 | 0.24 / 3.4–3.6 | 4,181–4,283 / 4,695–4,702 |
| 2B · 8,197+32 | 103.5–103.8 / 11.5–17.1 | 107.8–108.1 / 13.1–18.9 | 139–140 / 52–59 | 149–156 / 58–68 | 0.30 / 1.7–2.4 | 5,729–6,133 / 8,272–8,292 |
| 2B · 16,386+64 | 307.8–314.3 / 22.7–25.6 | 324.6–331.5 / 26.8–29.0 | 267–273 / 55–64 | 280–294 / 63–68 | 0.19–0.20 / 2.2–2.4 | 6,814–6,840 / 8,273–8,291 |

All `length`, slower throughout. Identical cross-engine text on 0.8B
16K and 2B 8K +32 only. Excluded 2B 8K +64 (`length` vs `stop` at 64
in both orders). One earlier 2B startup refused 10,752 MiB after host
headroom fell to 10,704; resampled after reading sources. All workers
joined and X2 returned to baseline. No sustained vLLM claim.

### Indexed CPU readout and peer prefill

X2 vs `0b8bea5f`, same raw originals, two runs per build, +64 `length`.
C1: 17,408 context, four successive prompts per launch, each after a
32+8 warmup. Grouped value reads and admitted KV suffix publication
on ordinary readouts. Prior → new, seconds except post-first ms/token:

| Model · inputs | First text | Elapsed | Post-first |
| --- | ---: | ---: | ---: |
| 0.8B · 1,033 | 6.73–6.92 → 6.63–6.72 | 8.52–8.75 → 8.43–8.48 | 28–29 → 28–29 |
| 0.8B · 2,063 | 14.23–14.25 → 14.03–14.16 | 16.35–16.36 → 16.03–16.14 | 33–34 → 32 |
| 0.8B · 8,197 | 74.5–75.4 → 68.2–68.6 | 81.4–82.5 → 71.6–72.1 | 109–112 → 54–55 |
| 0.8B · 16,386 | 250–252 → 182–185 | 266–267 → 187–191 | 238–247 → 86 |
| 2B · 1,033 | 10.61–10.74 → 10.50–10.58 | 13.82–13.96 → 13.79–13.83 | 51 → 52 |
| 2B · 2,063 | 21.96–21.97 → 21.45–22.06 | 25.46–25.51 → 24.92–25.56 | 55–56 → 55–56 |
| 2B · 8,197 | 106 → 98–99 | 115 → 103–104 | 135–136 → 76–78 |
| 2B · 16,386 | 316 → 245–246 | 333–334 → 252 | 271–273 → 109–110 |

C2: 3,072 context, 1,033 and 1,044 inputs. Also enable per-session
prompt windows when resident and budgeted. Prior, new, new, prior:

| Model | P95 first text s | P95 elapsed s | Output tok/s | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 46.1–46.6 → 14.5–14.6 | 48.4–49.0 → 16.7–16.8 | 2.61–2.65 → 7.63–7.64 | 2,282–2,330 → 2,828–2,893 |
| 2B | 82.6–84.5 → 22.5–23.1 | 86.6–88.3 → 26.5–26.9 | 1.45–1.48 → 4.75–4.84 | 4,865–5,092 → 5,277–5,502 |

Identical usage and replies throughout. Higher C2 RSS. Split 2B C1 2K
elapsed, slower 2B 1K post-first. Long C1 still behind the fresh vLLM
measurements above; these A/Bs compare ZG builds only. No prefix hits,
workers joined, no incremental device use.

**Fresh C2 controls.** Same workload, vLLM CPU as above with two slots,
two later launches per model. Warmup and both requests reproduced
separate concurrent finite-logprob controls in each run. Identical work,
no identical measured text across engines. All exited 0, no device delta.

| vLLM | P95 first text s | P95 elapsed s | Output tok/s | P95 SSE gap ms | Mean post-first ms/token | Max child RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 0.85–1.13 | 2.87–4.48 | 28.5–44.5 | 44–121 | 35–58 | 4,549–4,567 |
| 2B | 1.66–2.42 | 5.87–6.82 | 18.8–21.8 | 66–67 | 60–87 | 8,194–8,275 |

ZG lost both on elapsed, principally prefill. ZG P95 gap 48 / 77–82 ms,
mean post-first 36 / 62–64 ms. Not interleaved or a sustained comparison.

## Same-file GGUF serving on X2

31 Dec · Qwen3.5 0.8B Q4_K_M (`bd258782e35f7f45…`), `8ce88f2a`
vs llama.cpp 1.1.1 `1579b02`. Same original GGUF and prompt bytes,
private `/v1/completions` streams, distinct 8-output warmup before each
wave, greedy, no prefix cache. Fresh servers Z/L then L/Z; two observations
per engine, not confidence intervals. One ZG worker, 16 Rayon/OMP threads,
6 GiB host and on gfx1151 24 GiB device. llama-server 16 threads incl.
batch, CPU build `-ngl 0` or HIP `-ngl all`, slots = concurrency, no
prompt cache, RAM cache or context shift. Same hardware and slot lengths,
not identical arithmetic, KV formats or enforced memory caps. Layer
placement is not operator tracing. Services exited cleanly and X2 returned
to 274,448,384 B VRAM and no KFD clients.

[Medium](../../tools/serve-workloads/README.md#medium-crossed-inputoutput-family)
with cap **64**, not the default 128/256. First of three prompts at C1,
3,072 positions. All eight engine pairs below delivered the same counts
(`length`), not the same text. CPU cap 128 excluded: stopped after 78 vs
114 and 94 vs 114. Entries are **ZG / llama.cpp**, ranges over both orders.
First text includes prefill and serving. Post-first is elapsed after first
text divided by remaining tokens, not a device decode timer or true ITL.

| Backend · actual inputs | Output tok/s | First text s | End-to-end s | Post-first ms/token | P95 SSE gap ms |
|---|---:|---:|---:|---:|---:|
| CPU · 1,028 | 32.2–33.4 / 50.8–52.1 | 1.29–1.32 / 0.74 | 1.91–1.99 / 1.23–1.26 | 10.0–10.7 / 7.8–8.3 | 10.4–11.5 / 8.2–10.7 |
| CPU · 2,048 | 18.5–19.3 / 37.6–38.3 | 2.62–2.78 / 1.15–1.18 | 3.32–3.46 / 1.67–1.70 | 10.8–11.0 / 8.3–8.4 | 11.6–12.0 / 9.3–9.5 |
| HIP · 1,028 | 12.7–13.7 / 154.7–158.1 | 3.77–4.15 / 0.10 | 4.65–5.05 / 0.40–0.41 | 14.0–14.3 / 4.7–4.9 | 14.5–15.7 / 5.1–5.5 |
| HIP · 2,048 | 7.7–8.6 / 123.8–127.7 | 6.56–7.38 / 0.20 | 7.46–8.29 / 0.50–0.52 | 14.3–14.5 / 4.8–5.0 | 15.0–15.1 / 5.4–5.6 |

C1 max RSS MiB across both lengths: CPU 760–787 / 916, HIP 1,354–1,355 /
788–790. Sampled HIP VRAM delta (0.5 s) 1,210 / 917 MiB. Separate HIP
placement check: 25/25 layers offloaded to ROCm0.

**Concurrency sweep.** First C of eight prompts, actual inputs 1,033,
1,044, 1,029, 1,026, 1,005, 1,022, 1,028, 1,029. Distinct 1,027+8 warmup,
2,048 positions per slot. One simultaneous wave per fresh server, not a
sustained arrival test. Output tok/s uses all delivered tokens over offered
wall time. Latencies are within-wave P95. Do not compare this C1 to the
three-prompt population as a revision delta.

| Backend · C | Output tok/s | First text s | End-to-end s | P95 SSE gap ms | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| CPU · 1 | 31.8–33.1 / 56.8–57.5 | 1.28–1.34 / 0.61–0.63 | 1.93–2.01 / 1.11–1.12 | 11–12 / 8–10 | 731–750 / 901–902 |
| CPU · 2 | 32.2–32.6 / 63.4–68.1 | 2.62–2.63 / 1.12–1.26 | 3.93–3.98 / 1.88–2.02 | 23–24 / 13–15 | 785–823 / 987–988 |
| CPU · 3 | 32.6–33.1 / 67.2–67.3 | 3.88–3.91 / 1.76–1.85 | 5.79–5.89 / 2.85 | 33–35 / 18–22 | 856–876 / 1,075 |
| CPU · 4 | 32.2–32.3 / 72.7–73.1 | 5.25–5.29 / 2.31–2.32 | 7.91–7.94 / 3.50–3.52 | 45 / 22–25 | 920–929 / 1,163–1,164 |
| CPU · 5 | 32.3–32.8 / 67.1–73.1 | 6.46–6.65 / 2.97–3.36 | 9.76–9.92 / 4.38–4.76 | 59–60 / 25–33 | 977–1,004 / 1,250 |
| CPU · 6 | 32.3–32.6 / 73.1 | 7.74–8.01 / 3.70–3.71 | 11.79–11.88 / 5.25 | 68–70 / 29 | 1,035–1,077 / 1,336 |
| CPU · 7 | 31.9–32.2 / 69.5–75.7 | 9.33–9.42 / 4.10–4.47 | 13.89–14.05 / 5.92–6.45 | 81 / 38–59 | 1,138–1,243 / 1,421–1,423 |
| CPU · 8 | 31.6–32.3 / 73.8–76.1 | 10.62–10.73 / 4.78–5.04 | 15.85–16.19 / 6.72–6.93 | 95–97 / 37–41 | 1,181–1,252 / 1,508–1,527 |

CPU lost every width on throughput and latency despite lower RSS. Mean
post-first ms/token grew from 10.4–10.5 / 7.8–8.0 to 84.2–87.7 / 38.6–42.0.
No throughput uplift from concurrency for ZG.

HIP used the largest available power-of-two decode cohort up to C (no
cohort at C1). llama.cpp reported 25/25 layers on ROCm0 throughout.

| HIP · C | Output tok/s | First text s | End-to-end s | P95 SSE gap ms | Sampled VRAM Δ MiB |
|---|---:|---:|---:|---:|---:|
| 1 | 12.8–13.3 / 140.9–145.2 | 3.94–4.08 / 0.13–0.14 | 4.82–4.98 / 0.44–0.45 | 14–17 / 5 | 1,138 / 904 |
| 2 | 13.6–14.2 / 205.3–210.3 | 7.23–7.42 / 0.23–0.25 | 9.03–9.39 / 0.61–0.62 | 22–27 / 7 | 1,216 / 951 |
| 3 | 15.1–15.3 / 242.0–248.4 | 10.59–10.82 / 0.36–0.37 | 12.51–12.74 / 0.77–0.79 | 33 / 7–8 | 1,300 / 993 |
| 4 | 16.8–17.0 / 270.7–280.8 | 12.68–12.84 / 0.47–0.48 | 15.09–15.21 / 0.91–0.94 | 30–35 / 8–10 | 1,540 / 1,040 |
| 5 | 16.4 / 294.7–296.2 | 16.52–16.53 / 0.58 | 19.46–19.47 / 1.08 | 44–45 / 9 | 1,624 / 1,084 |
| 6 | 16.7–16.9 / 306.8–309.0 | 19.45–19.58 / 0.70 | 22.71–22.96 / 1.24–1.25 | 49–52 / 10–11 | 1,702 / 1,127–1,128 |
| 7 | 16.7–16.9 / 313.8–321.0 | 22.96–23.22 / 0.80–0.82 | 26.57–26.84 / 1.39–1.43 | 67–68 / 11–12 | 1,786 / 1,170–1,172 |
| 8 | 18.1–18.3 / 322.2–326.8 | 24.43–24.56 / 0.91–0.92 | 27.91–28.29 / 1.56–1.59 | 48–67 / 12 | 3,402 / 1,216 |

HIP lost every width, mostly before first text. Mean post-first ms/token
rose from 13.9–14.3 / 5.0 to 64.3–64.8 / 12.3–12.6. Peak RSS 1,354–1,355 /
789–1,082 MiB. All 64 CPU/HIP arms delivered the full 64 tokens per
measured request without reported prefix hits. This does not establish
text parity or saturation beyond C8.

**Other files, same build.** C1, first of eight, 3,072 positions. Both
servers delivered 1,033+64 and 2,063+64 (`length`) in both orders after
1,027+8 and 2,050+8. Same Q8_0 (`0ad885ffd4bb022f…`) or Q4_K_M
(`aaf42c8b7c3cab2b…`) per pair. All HIP controls reported 25/25 layers.
Only the 2,063-input Q8_0 replies matched across engines on both devices.

| Backend · source · inputs | Output tok/s | First text s | End-to-end s | Post-first ms/token | P95 SSE gap ms |
|---|---:|---:|---:|---:|---:|
| CPU · 0.8B Q8 · 1,033 | 25.1–25.8 / 38.3–43.1 | 1.70–1.74 / 0.82–1.04 | 2.48–2.54 / 1.48–1.67 | 12.3–12.7 / 10.1–10.6 | 13 / 12–14 |
| CPU · 0.8B Q8 · 2,063 | 14.3 / 25.4–27.3 | 3.61–3.65 / 1.55–1.78 | 4.47–4.48 / 2.34–2.52 | 13.0–13.9 / 11.8–12.6 | 14–17 / 14–16 |
| HIP · 0.8B Q8 · 1,033 | 13.1–13.4 / 124.8–127.7 | 3.74–3.85 / 0.12 | 4.76–4.89 / 0.50–0.51 | 16.3–16.5 / 6.0–6.2 | 17–19 / 6–7 |
| HIP · 0.8B Q8 · 2,063 | 7.8–7.9 / 107.0–109.3 | 7.01–7.13 / 0.20–0.21 | 8.06–8.18 / 0.59–0.60 | 16.6–16.7 / 6.0–6.2 | 17–19 / 6–7 |
| CPU · 2B Q4 · 1,033 | 19.0–19.6 / 32.1–33.5 | 2.16–2.19 / 0.99–1.07 | 3.27–3.36 / 1.91–1.99 | 17.5–18.6 / 14.6–14.7 | 20–23 / 17 |
| CPU · 2B Q4 · 2,063 | 11.3–11.4 / 18.9–19.7 | 4.43–4.44 / 2.12–2.30 | 5.62–5.68 / 3.24–3.39 | 18.8–19.9 / 17.4–17.8 | 20–23 / 21–23 |
| HIP · 2B Q4 · 1,033 | 10.6–10.7 / 80.3–82.7 | 4.66–4.72 / 0.24 | 5.96–6.02 / 0.77–0.79 | 20.6 / 8.5–8.8 | 22 / 9 |
| HIP · 2B Q4 · 2,063 | 6.1–6.2 / 65.7–66.4 | 9.02–9.10 / 0.42–0.43 | 10.34–10.42 / 0.96–0.97 | 20.9–21.0 / 8.5–8.8 | 22 / 9 |

Q8 / Q4 cases respectively: max CPU RSS MiB 1,090 vs 1,017 and 1,501 vs
1,978. HIP RSS 1,880 vs 813 and 2,672 vs 1,005. Sampled HIP VRAM delta
1,668 vs 1,138 and 2,206 vs 1,676 MiB. Both lost mainly on first text.

### HIP prompt row reuse

[Ordered recurrence and batched views](../plans/model-execution/TODO.md#execution-foundations)
vs the original `8ce88f2a` release, fresh servers in both orders. Same
configuration and prompt populations as above, including 64 actual outputs
and `length`. All old/new text matched. First text and elapsed are P95
seconds. C4 uses the same four distinct requests. 8K uses 9,216 slots per
sequence and the first of eight prompts. **Old → new**, not upstream.

| File · C · actual input | First text | Elapsed | Output tok/s | Mean post-first ms/token |
|---|---:|---:|---:|---:|
| 0.8B Q4 · 1 · 1,028 | 3.86–4.03 → 3.21–3.33 | 4.75–4.93 → 4.12–4.25 | 13.0–13.5 → 15.1–15.5 | 14.0–14.3 → 14.4–14.5 |
| 0.8B Q4 · 1 · 2,048 | 6.61–6.91 → 4.78–4.81 | 7.55–7.81 → 5.71–5.73 | 8.2–8.5 → 11.2 | 14.3–14.9 → 14.5–14.8 |
| 0.8B Q4 · 1 · 8,197 | 37.32–38.19 → 29.19–29.20 | 38.55–39.41 → 30.40–30.43 | 1.62–1.66 → 2.10–2.11 | 19.3–19.5 → 19.3–19.5 |
| 0.8B Q4 · 4 · ~1K | 12.51–13.20 → 10.00–10.10 | 14.92–15.58 → 12.21–12.43 | 16.4–17.2 → 20.6–21.0 | 37.7–38.2 → 35.1–37.0 |
| 0.8B Q8 · 1 · 1,033 | 3.89–4.13 → 3.24–3.31 | 4.92–5.18 → 4.28–4.38 | 12.4–13.0 → 14.6–14.9 | 16.3–16.7 → 16.6–16.9 |
| 0.8B Q8 · 1 · 2,063 | 7.19–7.48 → 5.62–5.66 | 8.23–8.56 → 6.70–6.73 | 7.5–7.8 → 9.5 | 16.6–17.1 → 17.0–17.2 |
| 2B Q4 · 1 · 1,033 | 4.54–4.75 → 4.10–4.18 | 5.84–6.05 → 5.48–5.53 | 10.6–10.9 → 11.6–11.7 | 20.6–20.7 → 21.4–21.8 |
| 2B Q4 · 1 · 2,063 | 8.88–9.06 → 7.65–7.83 | 10.23–10.37 → 8.97–9.18 | 6.2–6.3 → 7.0–7.1 | 20.9–21.4 → 21.1–21.4 |

Retain four-column affine K. The same batch with eight columns on full
Q4_K/Q5_K prompt tiles passed arithmetic but lost both 2B comparisons
(6.57 vs 5.89–6.01 s; 10.69–10.80 vs 10.23–10.56 s) and 0.8B Q4 at
1,028. The generic kernel remains. Q8 used unchanged projection selection
in that trial. No separate attribution among the other changes. Gains are
in prefill; some single-request intervals rose, especially 2B at 1K
(P95 SSE gap 21.1–21.9 → 23.2–23.5 ms). Sampled VRAM deltas changed
by <1 MiB in retained pairs. Still well behind llama.cpp HIP at 1K/2K.

### CPU GGML prompt reuse

[Resident spans and SIMD kernels](../plans/model-execution/TODO.md#execution-foundations),
X2 Zen 5 vs `8ce88f2a`, same methods and prompt populations as the HIP
old/new comparison above. Both orders delivered the same text, counts
and `length` on every request. **Old → new**, P95 times in seconds.

| File · C · actual input | First text | Elapsed | Output tok/s | Mean post-first ms/token |
|---|---:|---:|---:|---:|
| 0.8B Q4 · 1 · 1,028 | 1.26–1.30 → 0.77–0.79 | 1.92–1.94 → 1.43–1.45 | 32.9–33.3 → 43.8–44.8 | 10.3–10.4 → 10.1–10.8 |
| 0.8B Q4 · 1 · 2,048 | 2.70–2.75 → 1.53–1.58 | 3.41–3.42 → 2.19–2.24 | 18.7–18.8 → 28.6–29.3 | 10.4–11.4 → 10.4–10.5 |
| 0.8B Q4 · 1 · 8,197 | 13.13–13.15 → 8.63–8.68 | 14.05–14.17 → 9.55–9.62 | 4.52–4.56 → 6.65–6.70 | 14.5–16.2 → 14.6–14.9 |
| 0.8B Q4 · 4 · ~1K | 5.32–5.36 → 4.96–4.97 | 7.94–8.03 → 7.57–7.64 | 31.9–32.2 → 33.5–33.8 | 41.8–42.5 → 41.8–42.5 |
| 0.8B Q8 · 1 · 1,033 | 1.77–1.80 → 1.23–1.24 | 2.54–2.58 → 2.03–2.06 | 24.7–25.1 → 31.1–31.5 | 12.3–12.5 → 12.8–13.0 |
| 0.8B Q8 · 1 · 2,063 | 3.56–3.58 → 2.56–2.67 | 4.44–4.45 → 3.38–3.53 | 14.4 → 18.1–18.9 | 13.9 → 13.1–13.7 |
| 2B Q4 · 1 · 1,033 | 2.10–2.15 → 1.45–1.54 | 3.21–3.28 → 2.54–2.65 | 19.5–20.0 → 24.2–25.2 | 17.5–17.9 → 17.3–17.6 |
| 2B Q4 · 1 · 2,063 | 4.38–4.51 → 3.12–3.15 | 5.57–5.70 → 4.31–4.35 | 11.2–11.5 → 14.7–14.8 | 18.9 → 18.9–19.1 |

All eight improved elapsed time, mostly prefill. The first batch (spans,
VNNI and range balance only) already delivered 2.27–2.33 s and 9.15–9.47 s
at 2,048 and 8,197 on Q4. Wide attention and recurrence together: mixed
increment, including slower 8K vs that trial; no individual attribution.
Peak RSS MiB, old → new: 0.8B Q4 C1 through 2K 812 → 807, 8K 1,058 →
1,012, C4 950 → 971; Q8 1,077 → 1,081; 2B 1,497 → 1,534. P95 SSE gap
at C4 46–47 → 45–46 ms; Q8 at 1,033 rose from 12.9–13.1 to 13.6–13.9 ms.
Still slower than the prior llama.cpp 1K/2K measurements. These are not
new upstream pairs or a claim for other ISAs. Timings predate the scalar
GDN signed-zero correction; X2 used the unchanged wide recurrence.

**CPU matrix panels** · X2, 2B Q4, 6 GiB host, C1. Same 1,033 /
2,063 +64 and ZG replies. One rerun: first text **1.19 / 2.58 s**,
elapsed **2.30 / 3.79 s**. Still behind the earlier 1.91–1.99 /
3.24–3.39 s on llama.cpp. No request disk reads, no hits, exit 0.

### Follow-up same-file serving

`c56a7e84` vs the same llama.cpp servers and settings, first of eight,
C1, 3,072 positions. Distinct 1,027+8 and 2,050+8 warmups. Both orders
completed +64 (`length`), no prefix hits. **ZG / llama.cpp**. 0.8B Q4_K_M
is the same `bd258782e35f7f45…` file, 2B Q8_0 is `1b04acba82481755…`.
Not a direct delta against the first-of-three population above.

| Backend · source · inputs | Output tok/s | First text s | End-to-end s | Post-first ms/token | P95 SSE gap ms |
|---|---:|---:|---:|---:|---:|
| CPU · 0.8B Q4 · 1,033 | 44.3–46.5 / 57.8–61.8 | 0.75–0.80 / 0.55–0.58 | 1.38–1.44 / 1.03–1.11 | 10.0–10.3 / 7.8–8.4 | 10–11 / 10–11 |
| CPU · 0.8B Q4 · 2,063 | 26.1–27.6 / 32.1–39.0 | 1.63–1.72 / 1.11–1.48 | 2.32–2.45 / 1.64–2.00 | 11.0–11.5 / 8.3–8.4 | 11–14 / 10 |
| HIP · 0.8B Q4 · 1,033 | 15.4–15.5 / 146.9–149.5 | 3.22–3.24 / 0.12–0.13 | 4.12–4.14 / 0.43 | 14.2–14.4 / 4.7–5.0 | 16 / 5 |
| HIP · 0.8B Q4 · 2,063 | 9.7–9.8 / 120.7–122.2 | 5.65–5.72 / 0.22 | 6.56–6.62 / 0.52–0.53 | 14.4–14.5 / 4.8–4.9 | 15 / 5 |
| CPU · 2B Q8 · 1,033 | 15.6–16.3 / 20.6–20.8 | 2.42–2.48 / 1.63 | 3.92–4.10 / 3.08–3.10 | 23.8–25.7 / 23.1–23.3 | 26–30 / 25–27 |
| CPU · 2B Q8 · 2,063 | 9.2–9.5 / 12.1–13.0 | 5.10–5.35 / 3.43–3.78 | 6.72–6.98 / 4.91–5.29 | 25.8–25.9 / 23.5–24.0 | 28–30 / 27 |
| HIP · 2B Q8 · 1,033 | 10.7–10.9 / 50.5–64.8 | 4.25–4.34 / 0.23–0.29 | 5.89–5.99 / 0.99–1.27 | 26.1–26.2 / 12.0–15.4 | 27 / 12–30 |
| HIP · 2B Q8 · 2,063 | 6.5 / 54.8–55.3 | 8.09–8.22 / 0.40 | 9.77–9.88 / 1.16–1.17 | 26.4–26.7 / 11.9–12.1 | 27–28 / 12 |

All eight lost elapsed time and first text in both orders. Only Q8 CPU at
both lengths and Q8 HIP at 1,033 matched reply bytes across providers.
Peak RSS MiB (Q4; Q8): CPU 800 / 916; 2,228 / 2,178. HIP 1,354 / 790;
3,836 / 1,078. Sampled HIP VRAM deltas 1,210 / 918; 3,248 / 2,302 MiB.
All HIP controls reported 25/25 layers offloaded. Workers joined and X2
returned to baseline after every arm.

### CPU Q8 and HIP ordered tiles

[Sixteen CPU readers and common-root HIP tiles](../plans/model-execution/TODO.md#execution-foundations)
vs `c56a7e84`, X2, **old → new**, not llama.cpp. Same server settings,
first of eight (C4: 1,033/1,044/1,029/1,026 inputs), +64, `length`.
3,072 positions per sequence (C4: 2,048; 8K: 9,216). Both orders, fresh
servers. Identical text in all pairs. First text and elapsed: P95 seconds.

| Backend · file · C · input | First text | Elapsed | Output tok/s | Mean post-first ms/token |
|---|---:|---:|---:|---:|
| CPU · 0.8B Q8 · 1 · 1,033 | 1.18–1.19 → 0.98–0.99 | 1.98 → 1.77–1.80 | 32.2–32.3 → 35.5–36.0 | 12.5–12.8 → 12.6–12.7 |
| CPU · 0.8B Q8 · 1 · 2,063 | 2.59–2.61 → 2.06–2.11 | 3.45–3.47 → 2.90–2.95 | 18.5 → 21.7–22.0 | 13.6–13.7 → 13.3–13.4 |
| CPU · 0.8B Q8 · 1 · 8,197 | 11.94–12.16 → 10.19–10.23 | 13.03–13.28 → 11.27–11.34 | 4.82–4.91 → 5.65–5.68 | 17.3–17.8 → 17.1–17.6 |
| CPU · 0.8B Q8 · 4 · ~1K | 6.99–7.07 → 5.57–5.62 | 10.25–10.26 → 8.83–8.93 | 24.9–25.0 → 28.7–29.0 | 50.9–52.2 → 51.4–53.5 |
| CPU · 2B Q8 · 1 · 1,033 | 2.50–2.51 → 1.87–1.98 | 4.15–4.16 → 3.43–3.52 | 15.4 → 18.2–18.6 | 26.1–26.2 → 24.4–24.8 |
| CPU · 2B Q8 · 1 · 2,063 | 5.23–5.32 → 4.03–4.04 | 6.88–6.98 → 5.65–5.68 | 9.2–9.3 → 11.3 | 26.3–26.4 → 25.7–26.1 |
| HIP · 0.8B Q4 · 1 · 1,033 | 3.29–3.37 → 2.78–2.80 | 4.18–4.27 → 3.69–3.73 | 15.0–15.3 → 17.1–17.4 | 14.1–14.2 → 14.1–15.1 |
| HIP · 0.8B Q4 · 1 · 2,063 | 5.67–5.83 → 4.95–4.99 | 6.57–6.74 → 5.86–5.98 | 9.5–9.7 → 10.7–10.9 | 14.4–14.5 → 14.4–15.8 |
| HIP · 0.8B Q4 · 1 · 8,197 | 29.19–29.25 → 25.68–25.69 | 30.41–30.46 → 26.90–26.91 | 2.10–2.11 → 2.38 | 19.3 → 19.2–19.5 |
| HIP · 0.8B Q4 · 4 · ~1K | 9.90–10.10 → 9.00–9.02 | 12.18–12.29 → 11.19–11.24 | 20.8–21.0 → 22.8–22.9 | 34.8–36.2 → 34.7–35.2 |
| HIP · 2B Q8 · 1 · 1,033 | 4.19–4.26 → 3.71–3.75 | 5.85–5.91 → 5.36–5.42 | 10.8–10.9 → 11.8–11.9 | 26.2–26.4 → 26.2–26.5 |
| HIP · 2B Q8 · 1 · 2,063 | 8.53–8.55 → 8.17–8.23 | 10.21–10.22 → 9.84–9.89 | 6.3 → 6.5 | 26.6–26.7 → 26.4–26.5 |

Elapsed fell 9–19% on CPU and 3–13% on HIP, mostly before first text.
Not a decode gain: CPU C4 P95 SSE gap 55–57 → 58–63 ms, max RSS
1,189 → 1,275 MiB. HIP Q4 2K P95 gap 15.5 → 20.6 ms in one order;
sampled VRAM deltas changed by <1 MiB throughout. All processes retired;
no additional attribution among HIP changes.

### Two-bit same-file serving

`67751f80` vs llama.cpp, same C1 3,072-position method as [Q4/Q8](#follow-up-same-file-serving).
First of eight, warmups 1,027+8 and 2,050+8. All 32 arms delivered
1,033+64 then 2,063+64 (`length`), no prefix hits. UD-IQ2_XXS (0.8B
`a369165c8ec45a92…`, 2B `43aedbd2b03a3c2c…`) and UD-Q2_K_XL
(`8d992fef3b0bd269…`, `dbcf28421dece9c8…`). **ZG / llama.cpp**.

| File · backend · inputs | Output tok/s | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms |
|---|---:|---:|---:|---:|---:|
| 0.8B IQ2 · CPU · 1,033 | 19.7–20.5 / 59.4–60.2 | 2.31–2.40 / 0.55–0.62 | 3.12–3.24 / 1.06–1.08 | 12.8–13.3 / 7.0–8.4 | 13–14 / 9–13 |
| 0.8B IQ2 · CPU · 2,063 | 11.1–11.2 / 32.7–39.5 | 4.86–4.89 / 1.14–1.32 | 5.72–5.77 / 1.62–1.96 | 13.7–14.0 / 7.5–10.1 | 15 / 10 |
| 0.8B IQ2 · HIP · 1,033 | 18.0–18.3 / 164.0–165.9 | 2.66–2.73 / 0.12–0.13 | 3.49–3.55 / 0.38–0.39 | 13.1–13.2 / 4.1 | 14 / 5 |
| 0.8B IQ2 · HIP · 2,063 | 11.3 / 129.5–131.7 | 4.79–4.82 / 0.21–0.22 | 5.64–5.67 / 0.48–0.49 | 13.5 / 4.3 | 15 / 5 |
| 2B IQ2 · CPU · 1,033 | 9.2–9.3 / 36.7–38.2 | 5.41–5.51 / 0.85–0.88 | 6.89–6.98 / 1.67–1.74 | 23.4–23.5 / 13.1–13.6 | 25–26 / 16–17 |
| 2B IQ2 · CPU · 2,063 | 5.0–5.1 / 22.9–23.4 | 11.02–11.16 / 1.89 | 12.47–12.68 / 2.74–2.80 | 23.1–24.1 / 13.5–14.5 | 25–26 / 16–18 |
| 2B IQ2 · HIP · 1,033 | 14.1–14.2 / 97.3–98.1 | 3.38–3.42 / 0.23 | 4.49–4.53 / 0.65–0.66 | 17.6–17.7 / 6.7 | 19 / 7 |
| 2B IQ2 · HIP · 2,063 | 8.1–8.2 / 75.5–76.7 | 6.64–6.73 / 0.42 | 7.78–7.87 / 0.83–0.85 | 18.1–18.2 / 6.5–6.7 | 19 / 7 |
| 0.8B Q2 · CPU · 1,033 | 26.9–27.7 / 48.1–55.3 | 1.63–1.74 / 0.67–0.89 | 2.31–2.38 / 1.16–1.33 | 10.1–10.7 / 7.0–7.7 | 10–12 / 8–10 |
| 0.8B Q2 · CPU · 2,063 | 15.0 / 31.0–35.2 | 3.50–3.57 / 1.28–1.51 | 4.27–4.28 / 1.82–2.06 | 11.2–12.3 / 8.5–8.7 | 12–13 / 9–10 |
| 0.8B Q2 · HIP · 1,033 | 17.8–18.2 / 153.5–157.2 | 2.66–2.68 / 0.13 | 3.52–3.60 / 0.41 | 13.6–14.6 / 4.3–4.5 | 15–18 / 5 |
| 0.8B Q2 · HIP · 2,063 | 11.0–11.4 / 122.0–123.7 | 4.73–4.76 / 0.24 | 5.63–5.81 / 0.52 | 14.3–16.7 / 4.3–4.5 | 15–21 / 4–5 |
| 2B Q2 · CPU · 1,033 | 12.2–12.6 / 27.3–31.8 | 3.90–4.02 / 1.09–1.31 | 5.07–5.22 / 2.01–2.34 | 18.6–19.2 / 14.6–16.4 | 20 / 17–21 |
| 2B Q2 · CPU · 2,063 | 7.0–7.1 / 19.6–19.8 | 7.77–7.91 / 2.29–2.33 | 8.98–9.08 / 3.23–3.27 | 18.6–19.3 / 14.9–15.0 | 20–21 / 16–17 |
| 2B Q2 · HIP · 1,033 | 14.0–14.3 / 85.8–86.3 | 3.34–3.37 / 0.28 | 4.48–4.58 / 0.74 | 18.2–19.3 / 7.3 | 19–21 / 8 |
| 2B Q2 · HIP · 2,063 | 8.1–8.3 / 65.0–65.7 | 6.54–6.67 / 0.53 | 7.75–7.89 / 0.97–0.98 | 19.2–19.3 / 7.1–7.2 | 21–22 / 7–8 |

All lost first text, post-first and elapsed in both orders. Only 0.8B IQ2
at 2,063 CPU and 1,033 HIP matched text across providers. Peak CPU RSS MiB
in file order: 621/594, 1,031/1,051, 700/719, 1,248/1,376. HIP RSS
1,072/782, 2,005/957, 1,246/828, 2,373/1,041. Sampled VRAM delta
1,113/738, 1,625/1,192, 1,203/822, 1,807/1,382. All HIP controls
reported 25/25 layers. Workers joined; X2 returned to its lower idle
baseline (272,351,232 B, no KFD clients) after every arm.

### One-bit same-file serving

Same [two-bit comparison settings](#two-bit-same-file-serving), build and
actual counts, 32 further arms. IQ1_M (0.8B `127ec72f4210be4e…`, 2B
`9185687381602fe0…`) and Q1_0 (`d712bed807049494…`, `f53538d7b87b6644…`).
**ZG / llama.cpp**. All HIP controls reported 26/26 layers offloaded.

| File · backend · inputs | Output tok/s | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms |
|---|---:|---:|---:|---:|---:|
| 0.8B IQ1 · CPU · 1,033 | 21.6–22.3 / 60.4–64.5 | 2.10–2.13 / 0.57–0.62 | 2.86–2.97 / 0.99–1.06 | 12.1–13.3 / 6.7–7.0 | 13–14 / 8–9 |
| 0.8B IQ1 · CPU · 2,063 | 12.3–12.4 / 37.2–37.8 | 4.31–4.35 / 1.23–1.27 | 5.16–5.21 / 1.69–1.72 | 13.5–13.7 / 7.1–7.3 | 14–15 / 8 |
| 0.8B IQ1 · HIP · 1,033 | 17.4–18.2 / 170.1–175.2 | 2.71–2.86 / 0.12 | 3.51–3.67 / 0.36–0.37 | 12.8 / 3.9–4.1 | 13–14 / 4–5 |
| 0.8B IQ1 · HIP · 2,063 | 10.9–11.2 / 133.3–134.3 | 4.85–4.87 / 0.22 | 5.70–5.85 / 0.47–0.48 | 13.5–15.4 / 4.0–4.1 | 17–20 / 4–5 |
| 2B IQ1 · CPU · 1,033 | 10.2 / 33.0–36.1 | 4.91–4.92 / 0.98–1.17 | 6.25–6.30 / 1.77–1.94 | 21.3–21.9 / 12.1–12.5 | 22–25 / 13–15 |
| 2B IQ1 · CPU · 2,063 | 5.8 / 21.8–22.1 | 9.65–9.74 / 2.06–2.13 | 11.04–11.12 / 2.90–2.93 | 21.9–22.1 / 12.7–13.3 | 23 / 14–15 |
| 2B IQ1 · HIP · 1,033 | 12.9–13.5 / 89.9–92.7 | 3.64–3.81 / 0.31–0.32 | 4.73–4.95 / 0.69–0.71 | 17.3–18.2 / 5.9–6.3 | 18–20 / 6–7 |
| 2B IQ1 · HIP · 2,063 | 7.3–7.4 / 64.0–64.9 | 7.52–7.59 / 0.61 | 8.68–8.76 / 0.99–1.00 | 18.3–18.6 / 6.0–6.1 | 20–21 / 6–7 |
| 0.8B Q1 · CPU · 1,033 | 33.3–33.4 / 42.9–43.3 | 1.34–1.35 / 1.09–1.12 | 1.92 / 1.48–1.49 | 8.9–9.2 / 5.8–6.2 | 9–10 / 7–8 |
| 0.8B Q1 · CPU · 2,063 | 18.6–18.8 / 23.5–23.7 | 2.79–2.81 / 2.28–2.32 | 3.41–3.44 / 2.70–2.72 | 9.9–10.0 / 6.4–6.7 | 11 / 7–9 |
| 0.8B Q1 · HIP · 1,033 | 18.8–19.1 / 178.1–179.3 | 2.58–2.62 / 0.12 | 3.35–3.40 / 0.35–0.36 | 12.2–12.3 / 3.8 | 13 / 4 |
| 0.8B Q1 · HIP · 2,063 | 11.7–12.0 / 143.8–144.3 | 4.55–4.69 / 0.20 | 5.35–5.48 / 0.44 | 12.6 / 3.8 | 13–14 / 4 |
| 2B Q1 · CPU · 1,033 | 18.3 / 18.9–19.5 | 2.69–2.70 / 2.61–2.72 | 3.49–3.50 / 3.28–3.39 | 12.6–12.8 / 10.6–10.7 | 13–14 / 11 |
| 2B Q1 · CPU · 2,063 | 9.9–10.0 / 10.7–10.8 | 5.51–5.57 / 5.18–5.22 | 6.42–6.48 / 5.91–5.99 | 14.3–14.4 / 11.7–12.1 | 15–16 / 16 |
| 2B Q1 · HIP · 1,033 | 14.7–14.8 / 113.4–117.4 | 3.31 / 0.22 | 4.33–4.35 / 0.54–0.56 | 16.2–16.5 / 5.2–5.4 | 17–18 / 5–6 |
| 2B Q1 · HIP · 2,063 | 8.2–8.3 / 86.8–88.0 | 6.67–6.79 / 0.39–0.40 | 7.71–7.85 / 0.72–0.74 | 16.6–16.8 / 5.2–5.4 | 17–20 / 5–6 |

All 16 lost elapsed and post-first in both orders. Only 2B Q1 CPU at
1,033 split first-text wins. Byte matches in both orders: Q1 CPU and
2B Q1 HIP at both lengths, 0.8B IQ1 CPU at 2,063 and 2B IQ1 HIP at
1,033. Agreement is not answer quality. Peak CPU RSS MiB in file order:
599/636, 1,046/1,185, 572/520, 920/858. HIP RSS 1,078/757, 2,024/938,
1,128/753, 2,054/962. Sampled VRAM delta 1,113/750, 1,625/1,202,
1,002/642, 1,406/982. No prefix hits. Workers joined and X2 returned
to the same idle state after every arm.

### Packed HIP producers and causal attention

[Packed status, Q8 wave sharing and closed attention](../plans/model-execution/TODO.md#execution-foundations)
vs `67751f80`, X2 gfx1151, 16-row tiles on both builds. Same [fresh-server
pairs](#cpu-q8-and-hip-ordered-tiles), **old → new**. C1 first of eight,
C4 first four, +64 actual outputs, `length`. Identical old/new text.
First text and elapsed are P95 seconds. Not new upstream results.

| File · C · input | First text | Elapsed | Output tok/s | Mean post-first ms/token |
|---|---:|---:|---:|---:|
| 2B Q8 · 1 · 1,033 | 3.71–3.74 → 3.02–3.06 | 5.35–5.37 → 4.55–4.59 | 11.9 → 13.9–14.1 | 25.8–26.0 → 24.3 |
| 2B Q8 · 1 · 2,063 | 7.78–7.93 → 5.79–5.83 | 9.43–9.59 → 7.35–7.38 | 6.7–6.8 → 8.7 | 26.3–26.4 → 24.7–24.8 |
| 0.8B Q4 · 1 · 1,033 | 2.79–2.80 → 2.07–2.10 | 3.67–3.86 → 2.81–2.85 | 16.6–17.4 → 22.4–22.7 | 14.0–16.7 → 11.8–11.9 |
| 0.8B Q4 · 1 · 2,063 | 4.96–5.00 → 3.33–3.36 | 5.94–6.04 → 4.10–4.12 | 10.6–10.8 → 15.5–15.6 | 15.1–17.2 → 12.1 |
| 0.8B Q4 · 1 · 8,197 | 25.62–25.63 → 18.75–19.02 | 26.83–27.04 → 19.87–20.13 | 2.37–2.39 → 3.18–3.22 | 19.2–22.4 → 17.6–17.8 |
| 0.8B Q4 · 4 · ~1K | 8.92–8.93 → 6.44–6.48 | 11.10–11.12 → 8.58–8.67 | 23.0–23.1 → 29.5–29.8 | 34.6–34.7 → 33.9–34.6 |
| 0.8B IQ2 · 1 · 1,033 | 2.69–2.74 → 1.96–1.98 | 3.52–3.56 → 2.64–2.67 | 17.9–18.2 → 24.0–24.2 | 13.1–13.2 → 10.9 |
| 0.8B IQ2 · 1 · 2,063 | 4.79–4.83 → 3.15–3.18 | 5.64–5.76 → 3.87–3.91 | 11.1–11.4 → 16.3–16.5 | 13.5–14.9 → 11.4–11.6 |

Elapsed fell 14.5–32.8% paired. P95 SSE gap improved throughout (C4
26.5–27.3 → 23.8–25.1 ms). Sampled VRAM deltas changed by <1 MiB.
All retired. No individual attribution among the changes.

### CPU two-bit prompt readers

X2 Zen 5 vs `67751f80`, same C1 setup as [the upstream comparison](#two-bit-same-file-serving).
**Old → new**, before the one-bit and Q6 vector changes. Identical text,
64 outputs each, `length`, no prefix hits. Both orders, times in seconds.

| File · input | First text | Elapsed | Output tok/s | Post-first ms/token |
|---|---:|---:|---:|---:|
| 0.8B IQ2 · 1,033 | 2.39–2.41 → 1.36–1.38 | 3.22–3.26 → 2.16–2.18 | 19.6–19.9 → 29.3–29.6 | 12.8–13.8 → 12.6–12.8 |
| 0.8B IQ2 · 2,063 | 4.93 → 2.77–2.83 | 5.79–5.83 → 3.64–3.69 | 11.0–11.1 → 17.3–17.6 | 13.7–14.3 → 13.8–13.9 |
| 2B IQ2 · 1,033 | 5.46–5.49 → 2.70–2.82 | 6.95–6.98 → 4.09–4.15 | 9.2 → 15.4–15.7 | 23.2–24.1 → 21.1–22.0 |
| 2B IQ2 · 2,063 | 11.10–11.15 → 5.57–5.65 | 12.58–12.63 → 6.98–7.11 | 5.1 → 9.0–9.2 | 22.7–24.4 → 22.4–23.1 |
| 0.8B Q2 · 1,033 | 1.71–1.78 → 1.48–1.49 | 2.39–2.45 → 2.14–2.18 | 26.1–26.8 → 29.3–29.9 | 10.7–10.8 → 10.5–10.9 |
| 0.8B Q2 · 2,063 | 3.49–3.54 → 2.99–3.00 | 4.18–4.27 → 3.71–3.74 | 15.0–15.3 → 17.1–17.2 | 10.8–11.5 → 11.4–11.7 |
| 2B Q2 · 1,033 | 3.84–3.89 → 3.34–3.41 | 4.98–5.05 → 4.47–4.50 | 12.7–12.9 → 14.2–14.3 | 18.0–18.4 → 17.3–17.8 |
| 2B Q2 · 2,063 | 7.89–7.91 → 6.88–6.90 | 9.10–9.16 → 8.09–8.12 | 7.0 → 7.9 | 19.1–19.8 → 19.2–19.4 |

Elapsed fell 9.6–44.8%, chiefly prefill. Not a uniform decode gain:
0.8B Q2 at 2,063 P95 gap 11.7 → 12.8 ms in one order. Peak RSS MiB
in file order 634 → 615, 1,030 → 1,024, 671 → 695, 1,226 → 1,212.
Workers joined, GPU idle. Still behind the earlier llama.cpp times.

### CPU one-bit and vector readout

X2 vs `67751f80`, same setup as [the first Q1 pairs](#one-bit-same-file-serving).
**Old → new**, C1, +64 in both orders, first text and elapsed in seconds.
Identical text. [Masked Q1, vector Q6 and IQ1 readers](../plans/model-execution/TODO.md#execution-foundations)
together, not a separate attribution to Q6. Elapsed fell 16.2–26.3%.

| File · input | First text | Elapsed | Output tok/s | Post-first ms/token |
|---|---:|---:|---:|---:|
| 0.8B Q1 · 1,033 | 1.28–1.34 → 0.98–1.02 | 1.84–1.89 → 1.50–1.55 | 33.8–34.8 → 41.2–42.6 | 8.8–8.9 → 8.2–8.5 |
| 0.8B Q1 · 2,063 | 2.78–2.82 → 2.06–2.14 | 3.40–3.42 → 2.61–2.70 | 18.7–18.8 → 23.7–24.6 | 9.5–9.8 → 8.6–8.9 |
| 2B Q1 · 1,033 | 2.68–2.69 → 1.88–1.92 | 3.54–3.55 → 2.61–2.69 | 18.0–18.1 → 23.8–24.5 | 13.4–13.9 → 11.6–12.3 |
| 2B Q1 · 2,063 | 5.55–5.61 → 4.05–4.09 | 6.50 → 4.85–4.89 | 9.8–9.9 → 13.1–13.2 | 14.1–15.1 → 12.7 |
| 0.8B IQ1 · 1,033 | 2.10–2.15 → 1.54–1.61 | 2.89–2.91 → 2.30–2.42 | 22.0–22.2 → 26.5–27.8 | 12.2–12.4 → 12.1–12.9 |
| 0.8B IQ1 · 2,063 | 4.38–4.39 → 3.27 | 5.21 → 4.11 | 12.3 → 15.6 | 13.1–13.2 → 13.3–13.4 |
| 2B IQ1 · 1,033 | 4.90–5.02 → 3.40–3.48 | 6.17–6.39 → 4.71–4.84 | 10.0–10.4 → 13.2–13.6 | 20.2–21.8 → 20.8–21.5 |
| 2B IQ1 · 2,063 | 9.67–9.92 → 6.98–6.99 | 11.01–11.30 → 8.33–8.34 | 5.7–5.8 → 7.7 | 21.2–21.9 → 21.4–21.5 |

**Fresh Q1_0 matched pairs, ZG / llama.cpp CPU.** Both completed the
same work and text (`length`) without prefix hits. 16 threads, 3,072
positions, actual inputs below. RSS is maximum across both lengths.

| File · inputs | Output tok/s | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| 0.8B · 1,033 | 40.3–41.2 / 40.9–43.8 | 1.02–1.07 / 1.11 | 1.55–1.58 / 1.46–1.56 | 8.2–8.4 / 5.5–7.1 | 8.4–9.0 / 7.3–8.3 | 580 / 520 |
| 0.8B · 2,063 | 23.8–24.2 / 22.7–23.2 | 2.08–2.13 / 2.33–2.40 | 2.65–2.69 / 2.76–2.82 | 8.9 / 6.6–6.9 | 9.3–10.2 / 7.8–10.0 | 580 / 520 |
| 2B · 1,033 | 23.3–23.5 / 19.3–19.6 | 1.98–2.02 / 2.60–2.65 | 2.72–2.74 / 3.26–3.31 | 11.5–11.7 / 10.5 | 12.1–12.3 / 12.1–16.3 | 933 / 858 |
| 2B · 2,063 | 13.1–13.2 / 10.7 | 4.06–4.12 / 5.27–5.29 | 4.84–4.87 / 5.99–6.01 | 11.9–12.5 / 11.3–11.4 | 12.8–13.0 / 12.1–13.0 | 933 / 858 |

2B elapsed wins 16.0–19.1%, 0.8B at 2,063 wins 2.8–6.1%. At 1,033
0.8B won by 0.7% then lost by 8.5%. First text faster throughout,
post-first slower throughout. More host memory. Shutdown and retirement
passed. No accuracy or saturation claim.

### HIP 32-position prefill

X2, [16-row control](#packed-hip-producers-and-causal-attention) →
32-row tiles, same 32-position scheduling quantum. Fresh servers, both
orders, same inputs and identical +64 replies, no prefix hits. P95
first text and elapsed in seconds. Not upstream pairs.

| File · C · input | First text | Elapsed | Output tok/s | Mean post-first ms/token |
|---|---:|---:|---:|---:|
| 0.8B Q4 · 1 · 1,033 | 2.06–2.07 → 1.95–1.96 | 2.81–2.82 → 2.70–2.73 | 22.7–22.8 → 23.5–23.7 | 11.9–12.0 → 11.8–12.1 |
| 0.8B Q4 · 1 · 2,063 | 3.34–3.36 → 2.83–2.89 | 4.13–4.21 → 3.61–3.66 | 15.2–15.5 → 17.5–17.7 | 12.1–13.7 → 12.3 |
| 0.8B Q4 · 1 · 8,197 | 19.20–19.25 → 15.55–15.59 | 20.33–20.39 → 16.67–16.72 | 3.14–3.15 → 3.83–3.84 | 17.8–18.0 → 17.8–17.9 |
| 0.8B Q4 · 4 · ~1K | 6.52–6.56 → 6.21–6.27 | 8.67–8.73 → 8.38–8.41 | 29.3–29.5 → 30.4–30.6 | 34.0–34.4 → 34.1–34.4 |
| 2B Q8 · 1 · 1,033 | 3.09–3.27 → 2.90–2.95 | 4.62–4.81 → 4.43–4.47 | 13.3–13.9 → 14.3–14.4 | 24.3–24.4 → 24.1–24.3 |
| 2B Q8 · 1 · 2,063 | 5.85–5.87 → 5.38–5.41 | 7.40–7.44 → 6.93–6.95 | 8.6 → 9.2 | 24.5–24.8 → 24.5–24.6 |

Elapsed fell 2.9–18.3%. Post-first mixed; 8K P95 gap rose 19.1 →
20.4 ms in one order. <1 MiB change in sampled VRAM deltas. All retired.

### HIP dense attention tiles

X2 gfx1151 vs `f1e35aca`. Four consecutive queries per key wave, 64-key
stripes across heads, four independent value reductions per load. Check
KV at the producer instead of rereading both planes at publication. Joint
change, not an attribution to one kernel. Fresh servers, new / prior / prior /
new. Same files, prompts, usage and text in all ten cases. Zero prefix hits.
27B +32, others +64; P95 times in seconds, prior → new.

| File · C · input | First text | Elapsed | Output tok/s | Mean post-first ms/token |
| --- | ---: | ---: | ---: | ---: |
| 27B IQ1 · 1 · 1,033 | 25.31–25.33 → 24.98–25.02 | 28.46 → 28.00–28.04 | 1.12 → 1.14 | 101–102 → 97 |
| 27B IQ1 · 1 · 2,063 | 47.00–47.13 → 46.89–46.95 | 50.09–50.22 → 49.86–49.94 | 0.637–0.639 → 0.641–0.642 | 100 → 96 |
| 27B IQ1 · 1 · 8,193 | 231 → 197–200 | 236 → 202–205 | 0.135–0.136 → 0.156–0.159 | 159–160 → 145–147 |
| 27B IQ1 · 1 · 16,389 | 1,164–1,165 → 450–453 | 1,172–1,173 → 458–460 | 0.027 → 0.070 | 256–257 → 243–244 |
| 0.8B Q4 · 1 · 1,033 | 1.94 → 1.89–1.90 | 2.69 → 2.63–2.70 | 23.76–23.80 → 23.72–24.32 | 11.9 → 11.7–12.6 |
| 0.8B Q4 · 1 · 2,063 | 3.38–3.40 → 3.25–3.34 | 4.15–4.18 → 4.01–4.10 | 15.3–15.4 → 15.6–15.9 | 12.1–12.3 → 12.2 |
| 0.8B Q4 · 1 · 8,197 | 15.39–15.41 → 12.07–12.12 | 16.50–16.53 → 13.17–13.19 | 3.87–3.88 → 4.85–4.86 | 17.8 → 17.0–17.5 |
| 0.8B Q4 · 4 · ~1K | 6.79–6.81 → 6.71–6.80 | 8.94–8.96 → 8.76–8.78 | 28.6 → 29.2 | 34.1 → 31.4–32.5 |
| 2B Q8 · 1 · 1,033 | 2.94–2.97 → 2.91–2.94 | 4.47–4.49 → 4.40–4.46 | 14.2–14.3 → 14.3–14.5 | 24.2–24.3 → 23.5–24.1 |
| 2B Q8 · 1 · 2,063 | 5.60–5.61 → 5.40–5.41 | 7.14–7.16 → 6.93 | 8.94–8.96 → 9.23–9.24 | 24.4–24.7 → 24.2 |

Elapsed split at 0.8B 1K C1 (+4 / −57 ms); C4 first text split. P95
SSE gap 258–259 → 245–247 ms at 27B 16K, 12.5–12.8 → 12.2–14.5 ms
at 0.8B 1K C1. No storage reads on either 16K arm, peak RSS ≤8,729 MiB,
sampled VRAM delta within 1 MiB of prior in each case. All workers joined,
idle baseline restored. Still behind [llama.cpp](#qwen38-27b-iq1-extended-histories).

### Shared prompt work

X2 C1, 3,072 context, no prefix hits. Same 1,033 and 2,063 inputs +64,
identical replies across builds. Two fresh servers per build; prior =
`b008aa04` code. Old → new, not new upstream comparisons.

| File · backend · inputs | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms |
| --- | ---: | ---: | ---: | ---: |
| 0.8B IQ2 · CPU · 1,033 | 1.27–1.33 → 1.05–1.07 | 2.06–2.13 → 1.86–1.90 | 12.5–12.8 → 12.9–13.2 | 13.2–13.8 → 15.5–16.3 |
| 0.8B IQ2 · CPU · 2,063 | 2.74–2.76 → 2.21 | 3.61–3.65 → 3.07–3.09 | 13.5–14.5 → 13.7–13.9 | 14.5–17.4 → 14.6–15.1 |
| 0.8B Q4 · HIP · 1,033 | 1.89–1.91 → 1.82–1.84 | 2.63–2.65 → 2.53–2.57 | 11.6–11.7 → 11.3–11.6 | 12.6–13.0 → 11.8–12.6 |
| 0.8B Q4 · HIP · 2,063 | 3.21–3.24 → 2.95 | 3.98–4.01 → 3.70–3.71 | 12.2 → 11.9 | 13.1 → 13.0 |
| 2B Q8 · HIP · 1,033 | 2.96 → 2.93–3.00 | 4.45–4.47 → 4.43–4.49 | 23.6–23.9 → 23.7–23.8 | 24.2–25.0 → 24.6–24.7 |
| 2B Q8 · HIP · 2,063 | 5.44–5.47 → 5.30–5.31 | 6.97–6.99 → 6.82–6.83 | 24.1–24.3 → 24.1 | 25.1–25.3 → 25.0 |

CPU IQ2 elapsed fell 10–16% in both orders. The gain came before first
text; 1K stream gaps grew. Peak RSS 621 vs 597 MiB. This is the combined
low-bit reader and attention change, not an isolated kernel result.

HIP follow-ups reused the two earlier controls. A separate kernel for
one eight-row prompt tile cost 0.42–0.61 s on Q4 at 1K. Reuse the same
grid orientation as full tiles. Q8 at 32 inputs per wave lost 2–4%; keep
that kernel dormant and use 16. After both changes Q4 improved at both
lengths, Q8 split at 1K and improved at 2K. Sampled device peaks within
1 MiB of prior. Servers exited 0 and idle VRAM/KFD returned throughout.

CPU BF16 two-channel scheduling on 0.8B trailed at both lengths in both
orders (8.61–8.78 / 16.10–16.30 s vs 8.42–8.67 / 15.91–15.93 s).
Restricting pairing to tails still took 8.76–8.98 / 16.15–16.16 s.
Keep the paired dot dormant and the prior four-reader production loop.

## Large GGUF serving on X2

31 Dec · `f5b47bc8` / llama.cpp 1.1.1 `1579b02`. Same GGUFs, C1,
4,096 context on HIP, 3,072 on CPU. Fresh servers in both orders.
Private `/v1/completions`,
uncached greedy SSE, distinct 5+1 warmup before each measured request.
First of eight Medium prompts per length, cap **32**. Same X2 and
16 threads, one ZG worker, live host budget and auto device admission.
Not identical KV, arithmetic or enforced memory limits. Ranges over the
two orders, ZG / llama.cpp. First text includes prompt and HTTP work;
post-first = remaining elapsed / 31, not timed device kernels.

### Qwen3.8 27B ROCm

Unsloth Q8_0 and UD-Q4_K_M (cache snapshots `59baa4fb…`, `4b25dff6…`),
UD-IQ2_XXS and UD-IQ1_M (files `f51f7340…`, `1b5165a7…`). gfx1151,
10.25–11 GiB ZG host. llama-server `-ngl all --load-mode none`: 66/66
layers on Q8 and Q4, 65/65 on both IQ files, plus 313–1,288 MiB
ROCm_Host model buffers. Not a claim that every op ran on device.
Forcing mmap on Q4 did not reach readiness in 3,600 s. Excluded that
attempt, retained the completed ZG arm; both non-mmap starts took <9 s.

| File · actual inputs | Output tok/s | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8 · 1,033 | 0.72–0.73 / 4.51–4.52 | 37.41–37.61 / 2.88–2.89 | 44.16–44.40 / 7.08–7.09 | 218–219 / 135 | 223–250 / 138–139 |
| Q8 · 2,063 | 0.40 / 3.25–3.26 | 73.06–73.13 / 5.63–5.66 | 79.81–79.94 / 9.83–9.85 | 218–220 / 135 | 221–228 / 137–138 |
| Q4 · 1,033 | 0.96–0.97 / 5.46–5.68 | 28.70–28.77 / 3.06–3.14 | 33.10–33.21 / 5.63–5.83 | 142–143 / 83–87 | 142–143 / 85–110 |
| Q4 · 2,063 | 0.53 / 3.60–3.96 | 56.26–56.49 / 5.48–6.32 | 60.64–60.87 / 8.08–8.90 | 141 / 83–84 | 144–145 / 85–87 |
| IQ2 · 1,033 | 1.18 / 7.35–7.37 | 23.95 / 2.92–2.93 | 27.10–27.12 / 4.34–4.35 | 102 / 46 | 102–108 / 47–48 |
| IQ2 · 2,063 | 0.63–0.64 / 4.41 | 47.29–47.34 / 5.81 | 50.41–50.44 / 7.25–7.26 | 100 / 46–47 | 101–102 / 49 |
| IQ1 · 1,033 | 1.17–1.18 / 7.57–7.59 | 24.07–24.09 / 2.88 | 27.19–27.27 / 4.21–4.22 | 101–103 / 43 | 106–108 / 44–45 |
| IQ1 · 2,063 | 0.63 / 4.43 | 47.53–47.69 / 5.86 | 50.60–50.77 / 7.22 | 99 / 44 | 100 / 46 |

Both orders lost all eight. Exact counts, `length`, no prefix hits.
Text repeated within engines and agreed across engines on Q8 and IQ2
only. Peak RSS / sampled VRAM delta in MiB (maximum over both starts):

| File | ZG RSS | llama.cpp RSS | ZG VRAM | llama.cpp VRAM |
| --- | ---: | ---: | ---: | ---: |
| Q8 | 1,057 | 2,173 | 34,233 | 26,830 |
| Q4 | 1,061 | 1,619 | 19,501 | 15,738 |
| IQ2 | 9,201 | 1,273 | 10,684 | 7,589 |
| IQ1 | 8,711 | 1,360 | 10,176 | 7,383 |

ZG retained the IQ sources on host as well as their device operands.
All measured servers exited 0; VRAM returned to 272,351,232 B, KFD empty
including after the failed mmap start.

**Input-first packed grids** · X2 gfx1151, one ZG rerun per file, same
workloads and 10.5 GiB host. Adjacent workgroups share weight rows when
multiple input groups fit. Unchanged ZG text, usage, finish and prefix
counts. 1,033 / 2,063 inputs, +32. Q4 first text 24.46 / 45.78 s,
end to end 28.84 / 50.16 s. Q8 first text 35.48 / 68.87 s, end to end
42.23 / 75.65 s. Post-first 141 ms Q4, 218–219 ms Q8. Faster prompts
than both earlier ZG orders, still behind llama.cpp. Same sampled device
footprint within 1 MiB. Both servers joined and X2 returned to idle.

**Q8 channel panels** · X2, same C1 bodies, 10 GiB host, auto VRAM.
Two → four channels, uniform scale loads and one status check per dot:
first text 25.22 / 48.95 → 17.79 / 33.88 s, elapsed 31.88 / 55.58 →
24.43 / 40.52 s. Same replies as both earlier llama.cpp orders, still
slower before and after first text. At [8,193+32](#qwen38-27b-hip-extended-histories)
elapsed 220.00 → 158.75 s (first text 150.68 s) vs earlier 26.09 s;
same ZG text, **different** upstream text. One rerun per length, no hits,
clean exits and VRAM/KFD back to idle. No new 16K result.

Eight channels on complete panels: 27B elapsed **23.66 / 38.91 /
152.76 s**, first text 16.99 / 32.29 / 144.68 s. Same C1 bodies and
replies. At 1K / 2K, 2B +64 elapsed 3.66 / 5.21 → 3.63 / 5.15 s
(first text 2.124 / 3.622 s); Qwen4 Q8 +32 slightly slower, 30.00 /
43.05 → 30.20 / 43.72 s (first text 18.05 / 31.04 s). One
run each; keep the shared selector for its larger dense-model gains.

**Shared K panels** · X2 gfx1151, fresh ZG C1 servers, 10.5 GiB host,
auto VRAM, 4,096 capacity. Same bodies and +32, one run per length.
ZG / retained llama.cpp controls above. No prefix hits; all `length`,
same ZG text, only IQ2 agreed with llama.cpp. All six ZG requests lost.
Servers exited 0, VRAM back at 272,351,232 B and KFD empty.

| File | Elapsed s · 1,033 | Elapsed s · 2,063 | First text s · 2,063 | Excess s before / after first text vs fastest 2K |
| --- | ---: | ---: | ---: | ---: |
| Q4 | 26.35 / 5.63–5.83 | 44.35 / 8.08–8.90 | 40.10 / 5.48–6.32 | 34.62 / 1.65 |
| IQ1 | 23.47 / 4.21–4.22 | 37.85 / 7.22 | 34.88 / 5.86 | 29.02 / 1.61 |
| IQ2 | 23.50 / 4.34–4.35 | 37.78 / 7.25–7.26 | 34.78 / 5.81 | 28.97 / 1.56 |

ZG 1K first text: 22.08 / 20.47 / 20.49 s in file order. Post-first
1K → 2K: 138 → 137, 97 → 96, 97 → 97 ms/token.

**Q4 prefill diagnosis, not a timing control.** Separate rocprofv3 trace:
first text 50.13 s vs 40.10 uninstrumented. IQ4_XS 11.11 s, Q5_K 8.95 s
and Q4_K 4.66 s together account for 24.72 of 35.05 kernel seconds.
RMS kernels add 3.54 s. Do not count the 15.06 s outside kernels and
copies as recoverable dispatch time. Request finished; profiler shutdown
stalled, stopped with user approval. VRAM returned to baseline, KFD empty.
The fastest llama.cpp log reports 5.475 s for 2,063 prompt tokens,
2,048 batch, 512 microbatch, 66/66 layers offloaded. Its 1.1.1 RDNA 3.5
MMQ source supports shared-memory tiles up to 128 token columns for all
three formats. Actual peer tiles were not traced.

**128-row turns, matrix tiles and fused RMS** · same X2 C1 protocol,
4,096 capacity, one fresh ZG server per file. ZG vs fastest retained
llama.cpp elapsed, seconds. No hits, 32 tokens, `length`. All replies
matched prior ZG. Q8 and IQ2 also matched llama.cpp. Each server exited 0;
VRAM back to 272,351,232 B, KFD empty.

| File | Elapsed · 1,033 | Elapsed · 2,063 | First text · 1K / 2K | Post-first ms/token · 1K / 2K | 2K excess s before / after first text |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8 | 20.53 / 7.08 | 34.78 / 9.83 | 14.45 / 28.73 | 196 / 195 | 23.09 / 1.85 |
| Q4 | 15.49 / 5.63 | 23.96 / 8.08 | 11.78 / 20.31 | 120 / 118 | 14.83 / 1.05 |
| IQ1 | 14.59 / 4.21 | 20.85 / 7.22 | 12.04 / 18.47 | 82 / 77 | 12.61 / 1.02 |
| IQ2 | 14.14 / 4.34 | 21.04 / 7.25 | 11.74 / 18.63 | 78 / 78 | 12.82 / 0.97 |

**64-token matrix tiles and four-key score waves.** Same public requests,
one fresh ZG run per file. Q8 1,033 / 2,063 +32 first text 12.94 / 24.76 s,
elapsed 18.25 / 30.06 s vs 7.08 / 9.83 s upstream. Post-first 171 ms/token
vs 135 ms. The 2K gap is now 19.13 s before and 1.10 s after first text.
2B Q8, 3,072 context and original full warmups, +64: first text 1.63 /
2.43 s, elapsed 2.82 / 3.66 s vs 0.99 / 1.16 s. ZG text unchanged;
only 2B at 2K differed from llama.cpp in these Q8 runs. No prefix hits,
all reached `length`. Clean shutdown and idle VRAM/KFD.

Q4 1,033 / 2,063 +32 first text 10.37 / 16.69 s, elapsed 14.02 / 20.29 s
vs 5.63 / 8.08 s. Post-first 118 / 116 ms. The 2K gap is 11.21 s before
and 1.00 s after first text. Prior ZG text, not llama.cpp text. No hits,
`length`, clean exit and idle return.

IQ1 / IQ2 elapsed 12.69 / 12.62 s at 1K; 16.86 / 17.18 s at 2K vs
7.22 / 7.25 s upstream. 2K first text 14.50 / 14.78 s, post-first
76 / 78 ms. 0.8B Q4, +64: 2.65 / 2.47 s vs 0.43 / 0.52 s at 1K / 2K;
1K slower than the last ZG run. All six reached `length` without hits,
prior ZG text, only IQ2 matching llama.cpp. Clean exits and idle return.

### Qwen3.8 27B CPU

Same IQ files and prompts as ROCm, llama.cpp CPU `-ngl 0 --load-mode mmap`.
Both orders trailed on every length. Each server repeated its own text;
only IQ2 at 1,033 matched across engines. All requests reached `length`
with zero cached IDs. All exits 0; no VRAM change or KFD clients.

| File · actual inputs | Output tok/s | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ2 · 1,033 | 0.42 / 2.05–2.07 | 68.54–69.31 / 11.68–11.73 | 75.90–76.48 / 15.49–15.65 | 231–237 / 123–127 | 249–254 / 139–153 |
| IQ2 · 2,063 | 0.22 / 1.19 | 140.42–141.19 / 23.04–23.09 | 148.24–149.11 / 26.94–27.00 | 252–256 / 124–128 | 267–273 / 142–145 |
| IQ1 · 1,033 | 0.43–0.44 / 2.04 | 65.78–67.20 / 11.84–11.87 | 72.94–74.32 / 15.67 | 230–231 / 123–124 | 248–250 / 162–174 |
| IQ1 · 2,063 | 0.23 / 1.15–1.18 | 132.95–133.68 / 23.30–23.72 | 140.66–141.18 / 27.16–27.77 | 242–249 / 125–130 | 263–264 / 138–151 |

10.25–10.5 GiB ZG host budget. Maximum RSS MiB: IQ2 7,762 / 7,817;
IQ1 7,339 / 7,371. IQ2 initially refused a 149 MiB cold reservation
with 98 MiB left after protected commitments. The 3,072-slot pair used
fresh headroom and the same actual requests, not a disabled guard.

**IQ1 CPU readers** · X2, 10.75 GiB host, same 1,033 / 2,063 /
[8,193](#qwen38-27b-iq1-extended-histories) +32 bodies. Following reader
alignment, folding the odd IQ1 scales into unsigned codes reduced elapsed
40.14 / 73.65 / 287.00 → 36.60 / 66.75 / 264.45 s. First text 29.52 /
59.23 / 252.85 s. Gathering four IQ1 entries together and expanding
XXS sign parity in parallel reduced elapsed further to **32.47 / 59.48 /
234.08 s**, first text 26.04 / 52.53 / 223.54 s. Sharing weight decode
across two 16-reader bands then gave **30.94 / 56.55 / 221.12 s**,
first text 24.50 / 49.59 / 210.17 s. One rerun per length per version,
same ZG replies, ≤0.3 MB request disk reads. Still behind llama.cpp
before and after first text. Different upstream replies. At 16,389 +32,
the two-band build (10 GiB host) took **492.82 / 512.83 s** first / total
vs 1,177.55 s total originally and 227.04 s on llama.cpp. Same ZG text,
0.4 MB storage reads. The 32- and 16-input grid readers still accounted
for 52% and 20% of a 97 Hz user CPU sample during prefill.

**Matrix panels and vectorized controls** · Same 1,033 / 2,063 / 16,389
+32, unchanged budgets and replies. First text **18.36 / 37.60 / 398.73 s**,
elapsed **24.73 / 44.36 / 418.32 s**. No hits or request disk reads.
At 16K this saved 94.51 s, almost entirely before first text; still 191 s
behind llama.cpp. In the new 97 Hz sample, 49% of user CPU went to the
four-output panel, 6% to its one-row tail and 14% to other paired grids.
One observation per length. No new 8K or upstream measurement.

**Shared output stripes and cached panels** · Against retained llama.cpp,
27B IQ1 elapsed 22.85 / 40.96 / 162.30 vs 15.67 / 27.16 / 101.65 s at
1,033 / 2,063 / 8,193 +32. First text 16.52 / 34.03 / 151.82 s; 54.40 s
of the 8K gap before first text. IQ2 elapsed 23.12 / 41.64 vs 15.49 /
26.94 s at the two shorter lengths. Unchanged ZG replies, no hits, `length`,
clean shutdown. 10.5 GiB host, 10 GiB at 8K. No GPU allocations.

Ragged band reuse, shared corrections and short IQ1 chains took 23.12 /
41.47 / 163.44 s on IQ1 and 23.99 / 42.20 s on IQ2. Sweeping 16 output
rows per activation block lost all five again: IQ1 23.95 / 42.58 / 167.55 s,
IQ2 24.55 / 44.29 s. Same ZG text. At 8K, 59.38 / 6.52 s excess before /
after first text, 1.62 MB request storage reads. Keep the generic window,
not the 16-row selector.

**Four outputs across K** · Dispatch per stripe, contiguous stores. IQ1
23.39 / 41.21 / 164.45 s; first text 17.08 / 34.55 / 153.56 s. At 8K,
56.14 / 6.66 s excess before / after first text with 0.45 MB read.
IQ2 23.94 / 42.42 s; first text 17.61 / 35.52 s. Recovered some of the
16-row loss, not faster than the first cached panels. All five matched
prior ZG text, only IQ2 at 1K matched llama.cpp. No hits, `length`,
clean exits, no device allocation.

**Windowed UD-Q4_K_M** · one pair, llama.cpp first, same snapshot and
workloads, mmap without repacking on llama.cpp. Previous ZG build above,
11,520 MiB host budget. No prefix hits, all four streams reached `length`,
text differed across engines at both lengths. Peak RSS 887 / 14,518 MiB.
Both providers exited 0, no GPU use. Excluded an earlier SSH interruption
with no recorded client result.

| Actual inputs + 32 | First text s | Elapsed s | Post-first ms/token | ZG read GB | Storage read GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,033 | 470.72 / 41.42 | 825.73 / 253.55 | 11,452 / 6,843 | 1,138 | 859 / 108 |
| 2,063 | 937.78 / 64.44 | 1,296.77 / 305.23 | 11,580 / 7,767 | 1,720 | 796 / 119 |

Per-request Linux `/proc/PID/io` deltas. ZG `rchar` includes cached
reads, not mmap faults; `read_bytes` depends on page-cache state.
The 30-row prefill limit required at least 35 and 69 scans before
decode. These are serving measurements, not storage benchmarks.

**Wider CPU scans and partial retention** · X2, same prompts, 11,264 MiB
host. One rerun against the pair above. Same ZG text, usage, zero prefix
hits and `length`. Peak RSS 7,913 MiB, readiness 32.53 s vs 30.04 s
previously. Workers joined, exit 0, VRAM unchanged. The two changes
were measured together, not independently.

| Actual inputs + 32 | First text s | Elapsed s | Post-first ms/token | ZG read GB | Storage read GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,033 | 68.41 | 254.65 | 6,008 | 311 | 202 |
| 2,063 | 131.32 | 321.14 | 6,123 | 330 | 220 |

3.24× / 4.04× faster end to end than the streaming control. Lower
post-first latency than llama.cpp in this pair, but still slower first
text and total. No repeatability or cross-engine text claim.

**Windowed Q8_0** · ZG first (`9e6e8356`), 11,520 MiB host, 3,072 slots.
Same 29,047,086,048-byte GGUF, mmap without repacking on llama.cpp.
No prefix hits, both replies identical, all streams reached `length`.
Peak RSS 8,071 / 14,339 MiB; readiness 57.06 / 74.95 s. Both exited 0,
workers joined, VRAM unchanged and KFD empty.

| Actual inputs + 32 | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | ZG read GB | Storage read GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,033 | 112.85 / 177.92 | 537.99 / 1,320.41 | 13,714 / 36,854 | 14,170 / 41,104 | 717 | 620 / 808 |
| 2,063 | 213.01 / 274.32 | 640.50 / 1,444.33 | 13,790 / 37,742 | 14,382 / 41,355 | 759 | 676 / 873 |

**llama.cpp first** · fresh servers, ZG `ee8d58bf` after shared directory
extraction, 11,264 MiB host. Same inputs and outputs in both orders,
zero hits, eight `length` streams total. Peak RSS 7,834 / 14,466 MiB,
readiness 60.05 / 73.65 s. Workers joined, both exited 0, no GPU use.

| Actual inputs + 32 | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | ZG read GB | Storage read GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,033 | 116.24 / 175.20 | 578.03 / 1,311.37 | 14,896 / 36,651 | 15,383 / 42,071 | 725 | 657 / 805 |
| 2,063 | 217.90 / 279.78 | 657.75 / 1,426.45 | 14,189 / 36,989 | 14,966 / 41,394 | 767 | 692 / 854 |

Elapsed speedups 2.27–2.45× / 2.17–2.26× in this storage-bound regime.
Not a fixed-build order isolation or a resident comparison.

### Qwen3.8 27B windowed CPU extended histories

X2 `b008aa04`, C1, 17,408 slots, 5+1 warmup per length, same 27B Medium
bodies as IQ1. ZG / llama.cpp CPU, mmap without repacking. No prefix hits.
Q4, 10.5 GiB host: ZG first, identical text at both lengths. Peak RSS
7,763 / 14,433 MiB. Post-first faster, first text over twice as slow.

| Inputs +32 | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | ZG read GB | Storage read GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,193 | 561 / 251 | 807 / 506 | 7,920 / 8,245 | 8,161 / 10,428 | 560 | 259 / 189 |
| 16,389 | 1,191 / 574 | 1,443 / 886 | 8,160 / 10,053 | 8,372 / 14,088 | 752 | 505 / 265 |

Later [shared CPU readers](../plans/model-execution/TODO.md#qwen-execution-matrix),
Q4 at 8,193 +32: first text 366.95 s, elapsed **633.44 s** vs earlier
llama.cpp 250.57 / 506.15 s. Same text; post-first rose from 245.51 to
266.49 s, storage reads from 259 to 329 GB. No new 16K run.

Q8, 11.25 GiB host, ZG alone: first text 866 / 1,794 s at 8K / 16K,
elapsed 1,358 / 2,285 s. Logical reads 1,101 / 1,469 GB, storage
900 / 1,265 GB. Peak RSS 8,380 MiB. llama.cpp completed 8K in 2,308 s
with different text; interrupted during 16K. No accepted Q8 pair, IQ2
not started. All completed streams reached `length`. Both ZG servers
joined and exited 0, Q4 control exited 0. After interruption no servers
remained, VRAM 272,351,232 B, KFD empty.

### Qwen3.8 27B IQ1 extended histories

X2 UD-IQ1_M, one pair each, ZG first, 17,408 slots per request, C1.
27B-tokenized Medium bodies, same compact 5+1 warmup, `length` +32,
no hits. ZG / llama.cpp. CPU host 10 GiB, HIP host 10.5 GiB and auto
VRAM. Upstream HIP reported 65/65 layers offloaded.

| Backend · inputs | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU · 8,193 | 542 / 97 | 554 / 102 | 379 / 136 | 405 / 160 | 0.058 / 0.315 |
| CPU · 16,389 | 1,157 / 222 | 1,178 / 227 | 663 / 154 | 685 / 172 | 0.027 / 0.141 |
| HIP · 8,193 | 231 / 23 | 236 / 24 | 159 / 46 | 159 / 48 | 0.136 / 1.311 |
| HIP · 16,389 | 1,165 / 48 | 1,173 / 50 | 257 / 48 | 260 / 50 | 0.027 / 0.641 |

Only HIP 8K text matched. Peak RSS MiB: CPU 9,444 / 8,130, HIP
8,665 / 1,363; sampled HIP VRAM delta 15,117 / 8,225 MiB. No process
storage reads on ZG's 16K HIP request. [Tiled attention](#hip-dense-attention-tiles)
later reduced elapsed to 458–460 s. Workers joined, exits 0, VRAM back
to 272,351,232 B, KFD empty.

### Qwen3.8 27B HIP extended histories

After [attention tiling](#hip-dense-attention-tiles), same inputs as IQ1,
C1 +32, 17,408 context. ZG first, one pair per file, host 10.25–10.5 GiB,
auto VRAM. llama.cpp offloaded 66/66 layers on Q4/Q8 and 65/65 on IQ2.
All reached `length`, no hits. ZG / llama.cpp:

| File · inputs | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4 · 8,193 | 197 / 22 | 203 / 25 | 185 / 84 | 188 / 87 | 0.158 / 1.291 |
| Q4 · 16,389 | 449 / 47 | 458 / 50 | 286 / 87 | 288 / 89 | 0.070 / 0.646 |
| Q8 · 8,193 | 296 / 22 | 304 / 26 | 262 / 138 | 262 / 142 | 0.105 / 1.226 |
| Q8 · 16,389 | 649 / 46 | 660 / 50 | 362 / 141 | 365 / 144 | 0.049 / 0.638 |
| IQ2 · 8,193 | 197 / 24 | 202 / 25 | 149 / 49 | 164 / 51 | 0.159 / 1.269 |
| IQ2 · 16,389 | 448 / 48 | 455 / 50 | 245 / 51 | 248 / 54 | 0.070 / 0.640 |

Lost throughout. Identical cross-engine text only at 16K on Q4 and Q8.
Peak RSS MiB (Q4, Q8, IQ2): 2,064 / 1,634, 1,930 / 2,182, 9,099 / 1,274.
Sampled VRAM deltas MiB: 24,585 / 16,580, 39,290 / 27,674, 15,625 / 8,431.
No ZG storage reads at 16K. Workers joined, exits 0, idle VRAM/KFD restored.

**27B Q8 matrix prefill** · X2 C1, 1,033 / 2,063 / 8,193 +32. The
64-input tile took 18.25 / 30.06 / 111.60 s. Wider channel and query
reuse regressed to 21.79 / 32.02 / 117.74 s without a decode win. At 8K,
first text rose from 104.85 to 111.01 s despite 94% device activity
(1 Hz sysfs, not kernel attribution). Retain the 64-channel primitive,
select 32 channels with eight queries. With wave packing this took
21.42 / 30.36 / 110.48 s. With padded LDS stores and only the selected
FP32 attention entry compiled, against the fastest retained llama.cpp:

| Inputs +32 | Elapsed s · ZG / fastest llama.cpp | First text s | Excess s before / after first text |
| --- | ---: | ---: | ---: |
| 1,033 | 18.41 / 7.08 | 13.10 / 2.88 | 10.21 / 1.12 |
| 2,063 | 28.85 / 9.83 | 23.53 / 5.63 | 17.90 / 1.12 |
| 8,193 | 107.70 / 26.09 | 100.92 / 21.80 | 79.12 / 2.48 |
| 16,389 | 246.40 / 50.16 | 236.45 / 45.80 | 190.65 / 5.59 |

Same ZG text, identical to llama.cpp except at 8K. No hits, `length`,
clean exits and idle VRAM/KFD. C1 with 5+1 warmup, not isolated device
timings. Fresh ZG servers at 8K and 16K, the latter after CPU-only
reselection. The retained peer ran 16K after 8K. Doubling history added
135.53 s to ZG first text vs 24.00 s upstream. The 16K gap before first
text is 32.41 s more than twice the 8K gap; not all of it is a
context-scaling loss. Post-first 321 vs 141 ms/token at 16K.

### Qwen4 35B-A3B raw inputs

Qwen4 [raw input](../../crates/zerogravity-model-qwen35/src/qwen4/tokenize/prompt.rs)
encodes control-looking text literally. llama-server recognizes special
IDs even on `/v1/completions`. Excluded both initial Q4 HIP timing pairs:
the Qwen3.5-rendered prompts yielded 1,051 / 1,033 and 2,082 / 2,063 IDs.
`llama-tokenize --no-parse-special` reproduced both native ID vectors.
The [placement comparison](#hip-window-weight-placement) used the same
literal input on both ZG builds and remains valid.

For matched Qwen4 streams use the same Medium user body on both sides,
without template controls, followed by `\n\nAnswer:\n`. Verified **every**
ID against `llama-tokenize` on all four split GGUFs using normal control
recognition: 1,025 and 2,055 inputs and five warmup IDs. No change to raw
or chat semantics. Not the same prompts as 27B.

### Qwen4 35B-A3B CPU

UD-Q4_K_XL, X2 C1, 3,072 slots. One pair in ZG / llama.cpp order,
10 GiB ZG budget, mmap with lazy PLE and no repack on llama.cpp.
Both providers reported zero cached tokens and `length` on both requests;
texts differed. Peak RSS 322 / 14,276 MiB. ZG committed 3,152 model
tokens including warmups. Workers joined; both exits 0, no GPU use.

| Actual inputs + 32 | First text s | Elapsed s | Post-first ms/token | ZG read GB | Storage read GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,025 | 109.89 / 56.95 | 174.70 / 67.68 | 2,091 / 346 | 259 | 70 / 22 |
| 2,055 | 218.32 / 80.76 | 289.85 / 89.81 | 2,307 / 292 | 394 | 100 / 34 |

**Retained projections and wider prompt scans** · Q4 rerun, 10.5 GiB
host, 2,902 MiB peak RSS. Same requests and ZG replies. Cold readiness
26.53 s. Worker joined, exit 0, no GPU use.

| Actual inputs + 32 | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | ZG read GB | Storage read GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,025 | 66.99 | 104.17 | 1,199 | 1,373 | 95 | 68 |
| 2,055 | 137.80 | 173.97 | 1,167 | 1,603 | 153 | 109 |

About 40% less elapsed than the streaming control at each length.
Logical reads fell at both; storage reads increased at 2K. Still behind
llama.cpp. Separate Haswell F32-KV replay matched all logits for the
first two decisions at each length, not a default-server text match.

**Remaining CPU files** · one pair each on the wider build, ZG first,
same 3,072 slots and 1,025 / 2,055 +32. ZG budgets 10.5 GiB IQ2,
10.75 GiB IQ1 and Q8. Same mmap/lazy/no-repack control as Q4. No hits,
all 12 streams reached `length`; text differed on all six pairs.

| File · inputs | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | ZG read GB | Storage read GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-IQ2_XXS · 1,025 | 52.38 / 6.29 | 71.08 / 7.48 | 603 / 39 | 688 / 46 | 62 | 33 / 0.22 |
| UD-IQ2_XXS · 2,055 | 102.94 / 10.76 | 122.71 / 12.08 | 638 / 43 | 744 / 49 | 99 | 38 / 0.16 |
| UD-IQ1_M · 1,025 | 50.09 / 4.94 | 70.06 / 5.95 | 644 / 33 | 743 / 38 | 60 | 32 / 0.08 |
| UD-IQ1_M · 2,055 | 103.91 / 9.04 | 123.01 / 10.34 | 616 / 42 | 688 / 55 | 95 | 43 / 0.07 |
| UD-Q8_K_XL · 1,025 | 94.69 / 48.33 | 148.55 / 68.20 | 1,737 / 641 | 2,029 / 1,293 | 126 | 107 / 81 |
| UD-Q8_K_XL · 2,055 | 189.97 / 145.78 | 241.24 / 165.42 | 1,654 / 634 | 1,845 / 1,106 | 202 | 165 / 99 |

Peak RSS MiB: IQ2 2,375 / 12,265, IQ1 2,278 / 11,602, Q8 4,481 / 14,037.

**llama.cpp first** · fresh servers, 10.5 GiB IQ2 and 11 GiB IQ1.
Each engine repeated its own text; identical work, no hits. IQ2 elapsed
75.02 / 7.13 and 124.01 / 11.88 s, IQ1 65.23 / 5.68 and 114.49 / 10.54 s.
ZG storage GB: IQ2 36 / 38, IQ1 15 / 25 at 1K / 2K. Both IQ controls
read less than 0.25 GB per timed request in either order. All lost on
first text and decode even where storage varied. Each ZG server committed
3,152 model tokens and joined workers. All exits 0; no GPU use.

**Retain expert planes and reuse verified extent boundaries** · X2 CPU,
two fresh ZG servers per file, second pass in reverse file order. Same
3,072 slots, 10.5–11 GiB budget, no hits, same ZG replies and counts as
above. Times exclude cold readiness. Changes measured together.

| File · inputs +32 | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | ZG read GB | Storage read GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IQ2 · 1,025 | 36.33–37.69 | 47.22–49.51 | 351–381 | 393–483 | 23–25 | 20–23 |
| IQ2 · 2,055 | 73.63–76.57 | 84.10–87.50 | 338–353 | 385–466 | 37–39 | 31–34 |
| IQ1 · 1,025 | 35.69–39.43 | 47.07–48.09 | 279–367 | 319–431 | 21 | 19–20 |
| IQ1 · 2,055 | 71.54–72.52 | 81.08–82.75 | 308–330 | 345–419 | 34 | 28–33 |
| Q4 · 1,025 | 52.52–53.97 | 82.14–85.64 | 955–1,022 | 1,088–1,103 | 61–62 | 55–60 |
| Q4 · 2,055 | 107.93–112.21 | 135.71–144.09 | 896–1,029 | 1,007–1,156 | 95–96 | 88–90 |
| Q8 · 1,025 | 82.07–83.37 | 129.56–130.53 | 1,521–1,532 | 1,717–1,785 | 99–100 | 90–94 |
| Q8 · 2,055 | 169.65–170.98 | 217.66–217.99 | 1,517–1,549 | 1,690–1,823 | 155–156 | 156–164 |

Peak RSS 7,916–8,803 MiB vs 2,278–4,481 on the preceding dense-only
runs. Readiness s: IQ2 19.0–19.5, IQ1 18.5, Q4 30.6–31.5, Q8 47.1–47.6.
Both repeats improved elapsed and post-first cost on every file and
length, but still lost on elapsed to llama.cpp. Q4 first text at 1K
beat the single upstream observation. Workers joined, exits 0, no GPU use.
IQ1 1,025 +32 matched independent Haswell F32-KV logits at **every**
decision and its decoded text matched the CPU streams, not default
llama-server. This distinguishes arithmetic profiles, not answer quality.

**Sparse authenticated reads** · X2, 11,008 MiB host, C1, same raw
inputs, no hits, `length` and clean shutdown. One fresh server per arm.

- Q4, 1,025 / 2,055 +32. Current ZG → fresh llama.cpp → earlier ZG
  reader with 512 KiB chunks. The two ZG runs returned identical text;
  llama.cpp differed. With 256 KiB chunks, first text 19.57 / 42.52 s
  vs llama.cpp 55.15 / 86.37 s, elapsed **48.21 / 64.96 vs 63.75 /
  94.47 s**. Post-first slower: 28.64 / 22.45 vs 8.61 / 8.10 s.
  Earlier ZG elapsed 54.98 / 75.05 s. Storage reads GB: 43 / 62 current,
  22 / 39 upstream, 52 / 79 earlier. Not a storage-independent win.
  With CPU matrix panels, first text 19.45 / 43.29 s, elapsed **45.83 /
  67.33 s**, storage 40 / 60 GB. Mixed vs the previous ZG result, still
  faster overall than the upstream pair. Same ZG replies; decode slower
  than upstream.
- IQ1, 512 → 128 KiB. At 1,025 / 2,055 +32 and 8,189 +64 elapsed
  24.05 / 41.45 / 220.28 → 22.77 / 36.27 / 202.77 s. Logical reads
  26 / 42 / 164 → 12 / 19 / 73 GB, storage 13 / 22 / 94 → 8 / 9 / 25 GB.
  Same ZG replies; slower than earlier llama.cpp with different text.
  Both geometries matched all 248,320 Haswell logits at every step from
  1,025 through 1,056. No new 16K timings.
- IQ1 with parallel selected attention, same inputs and ZG replies:
  elapsed 22.38 / 36.53 / **145.42 s**. First text 15.15 / 29.65 s
  at 1K / 2K. At 8,189 +64, first text
  188.45 → 132.16 s; logical reads 73 GB both, storage 25 GB both.
  No clear 1K/2K change. Still behind earlier llama.cpp at 8K (43–45 s).
  Haswell replay exact at 2,055–2,058 including masked PV and feedback.
  With two-band grid readers, 8,189 +64 again took 144.24 s (130.35 s
  first text, storage 30 GB), same reply and exact sparse replay.
- Shared CPU panels, IQ1: 1,025 / 2,055 +32 elapsed 22.04 / 43.20 vs
  5.68 / 10.34 s. First text 15.57 / 35.45 s. Logical reads 12 / 20 GB,
  storage 6 / 12 GB. Same ZG replies, no hits and clean shutdown. No
  improvement established on these routed workloads.

#### IQ1 CPU concurrency and longer histories

X2, UD-IQ1_M. Checked raw input IDs against `llama-tokenize`. One
interleaved ZG worker vs llama.cpp CPU, 3,072 positions per slot, first
*C* different 1K bodies (997–1,036 IDs), +32 each. ZG / llama.cpp;
P95 times across one wave, ranges where repeated. No hits, all `length`.
C1 from above. C2/C3 reuse llama.cpp-first controls, two new ZG waves
per width. C4–C8 one pair each, ZG first. ZG host 10.5–11 GiB.

| Width | Output tok/s | P95 first text s | P95 elapsed s | Mean post-first ms/token | P95 SSE gap ms | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.67–0.68 / 5.37–5.63 | 35.69–39.43 / 4.55–4.94 | 47.07–48.09 / 5.68–5.95 | 279–367 / 33–36 | 319–431 / 38–41 | 8,427–8,526 / 11,560–11,602 |
| 2 | 0.65–0.70 / 5.13 | 74–76 / 10.6 | 91–99 / 12.5 | 573–768 / 61 | 639–861 / 69 | 8,135–8,466 / 11,768 |
| 3 | 0.67–0.68 / 5.43 | 113–115 / 15.2 | 142–144 / 17.7 | 1,309–1,468 / 82 | 1,058–1,507 / 110 | 8,304–8,502 / 12,228 |
| 4 | 0.68 / 6.04 | 151 / 18.5 | 190 / 21.2 | 1,598 / 87 | 1,476 / 105 | 8,547 / 12,542 |
| 5 | 0.67 / 5.60 | 190 / 25.5 | 238 / 28.6 | 2,424 / 160 | 3,558 / 225 | 8,441 / 12,544 |
| 6 | 0.66 / 5.89 | 234 / 29.0 | 291 / 32.6 | 2,971 / 200 | 19,073 / 227 | 7,755 / 12,860 |
| 7 | 0.64 / 5.00 | 273 / 39.9 | 349 / 44.8 | 3,878 / 352 | 19,895 / 233 | 8,570 / 12,797 |
| 8 | 0.61 / 4.93 | 323 / 46.6 | 420 / 51.9 | 4,742 / 353 | 21,672 / 282 | 8,770 / 12,414 |

Before sharing placement across slots, C2/C3 P95 elapsed was 182.81 /
291.36 s, ZG logical reads 230 / 342 GB vs 46–48 / 72–75 GB now. Peak
RSS was only 557 / 726 MiB. ZG text repeated for each lane at every
width; llama.cpp replies varied with width. ZG throughput plateaued,
then fell; large SSE gaps from C6. Not sustained queue saturation.

**C1, 17,408 positions**, both orders, 10.75–11 GiB ZG. First ZG build
placed only at C1, second also handles wider workers. Identical ID lists,
no hits, all `length`, identical text per engine but not between engines.
Peak RSS 8,027–8,737 / 12,253–12,281 MiB. All workers joined, exits 0,
VRAM unchanged, KFD empty.

| Inputs +64 | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,189 | 363–368 / 40–42 | 383–389 / 43–45 | 317–320 / 46 | 329–370 / 64–69 | 0.165–0.167 / 1.43–1.50 |
| 16,378 | 756–768 / 87–90 | 776–792 / 90–92 | 332–380 / 45–46 | 366–423 / 58–73 | 0.081–0.082 / 0.69–0.71 |

### Qwen4 35B-A3B ROCm

Unsloth UD-Q8_K_XL, UD-Q4_K_XL, UD-IQ2_XXS and UD-IQ1_M. ZG host
9.75–10.75 GiB; [device placement](#hip-window-weight-placement) held
all selected matrices on all four files. llama-server `-ngl all
--load-mode none --lazy-mode on`: 42/42 layers, but lazy CPU-mapped
per-layer embedding (20,752 MiB on Q8, 10,987 MiB otherwise) and
515 / 273 MiB ROCm_Host model buffers. Not an all-GPU pair.

| File · actual inputs | Output tok/s | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8 · 1,025 | 0.155 / 13.53–14.16 | 176.98–177.34 / 1.12–1.17 | 205.81–206.35 / 2.26–2.36 | 930–936 / 37–38 | 978–979 / 38–40 |
| Q8 · 2,055 | 0.063–0.064 / 9.51–9.84 | 469.79–478.72 / 2.09–2.11 | 500.15–509.53 / 3.25–3.36 | 980–994 / 37–40 | 1,014–1,037 / 40–61 |
| Q4 · 1,025 | 0.189–0.191 / 17.86–18.08 | 143.37–144.77 / 0.96–1.02 | 167.87–169.27 / 1.77–1.79 | 790 / 24–27 | 840–846 / 26 |
| Q4 · 2,055 | 0.075 / 12.13–12.26 | 398.79–402.34 / 1.78–1.87 | 424.90–428.52 / 2.61–2.64 | 842–845 / 25–27 | 908–917 / 27–29 |
| IQ2 · 1,025 | 0.195–0.196 / 18.97–19.33 | 141.22–141.40 / 0.99–1.05 | 163.63–164.06 / 1.65–1.69 | 723–731 / 20–21 | 782–794 / 22 |
| IQ2 · 2,055 | 0.076 / 12.58–12.76 | 394.20–394.83 / 1.86–1.88 | 418.63–419.69 / 2.51–2.54 | 788–802 / 21 | 832–857 / 23–26 |
| IQ1 · 1,025 | 0.195 / 16.37–18.75 | 141.76–141.85 / 1.09–1.33 | 163.72–163.85 / 1.70–1.95 | 708–710 / 20 | 767–768 / 21–22 |
| IQ1 · 2,055 | 0.077 / 12.27–12.61 | 392.18–392.80 / 1.92–1.97 | 416.08–416.85 / 2.54–2.61 | 771–776 / 20 | 801–808 / 21–24 |

All eight lost in both orders. No cache hits. Each engine repeated its
own text; only Q4 agreed across engines at both lengths. Maximum RSS
and sampled VRAM delta in MiB:

| File | ZG RSS | llama.cpp RSS | ZG VRAM | llama.cpp VRAM |
| --- | ---: | ---: | ---: | ---: |
| Q8 | 671 | 2,112 | 62,943 | 37,234 |
| Q4 | 662 | 2,918 | 36,663 | 23,459 |
| IQ2 | 644 | 1,622 | 24,440 | 11,823 |
| IQ1 | 641 | 1,611 | 23,547 | 10,930 |

Each ZG arm committed 3,152 model tokens including warmups, no failures
or parked requests. All processes exited 0; idle VRAM/KFD restored.

**Grouped HIP experts** · one Q4 rerun with up to eight resident
SwiGLU chains per flight, wider contiguous tiles, producer status checks
and input-first packed grids. 10.75 GiB host. Same 36,760,508,116 B
placed, zero matrices streamed. Peak RSS 664 MiB; sampled VRAM delta
36,663 MiB. Same work, text and release as above.

| Actual inputs + 32 | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms |
| --- | ---: | ---: | ---: | ---: |
| 1,025 | 130.21 | 149.98 | 638 | 666 |
| 2,055 | 381.46 | 402.51 | 679 | 707 |

Lower elapsed and post-first than both previous ZG runs, far behind
llama.cpp. Not an isolated attribution to any one change.

**Batched recurrence and dense attention** · one further Q4 rerun,
10 GiB host. Same weight placement, delivered work and text. Peak RSS
663 MiB; sampled VRAM delta 36,673 MiB. Joined, exit 0, idle VRAM/KFD
restored.

| Actual inputs + 32 | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms |
| --- | ---: | ---: | ---: | ---: |
| 1,025 | 80.26 | 95.89 | 504 | 582 |
| 2,055 | 236.30 | 257.29 | 677 | 698 |

36% less elapsed at both lengths than the grouped expert run; the
2K post-first time barely changed. No isolated decode gain claimed.
Still 54× / 98× the paired llama.cpp times (1.77 / 2.64 s).

**Mapped experts and pooled attention** · 1 January, one fresh Q4 pair,
ZG first / llama.cpp HIP. Same raw IDs, identical text, no prefix hits,
`length` throughout. ZG committed 3,152 tokens including warmups. Auto
placement, 11.25 GiB host, same 36,760,508,116 B weights, no streamed
matrices. Control offloaded 42/42 layers with lazy per-layer embeddings.

| Actual inputs +32 | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms |
| --- | ---: | ---: | ---: | ---: |
| 1,025 | 31.68 / 1.04 | 46.28 / 1.80 | 471 / 24 | 595 / 27 |
| 2,055 | 64.70 / 1.80 | 79.22 / 2.56 | 468 / 24 | 548 / 25 |

52% / 69% less elapsed than the preceding ZG run, mostly before first
text. An earlier candidate before revising packed widths took 48.58 /
80.19 s. Not an isolated kernel result. The hybrid path still brings
intermediates back to the host between operations. Peak RSS 704 / 1,564
MiB, sampled VRAM delta 36,673 / 23,459 MiB, ready in 49.55 / 7.52 s.
Workers joined, both exited 0, VRAM back to 272,351,232 B, KFD empty.

**Resident prompt turns** · 1 January, X2. A separate instrumented Q4 run
(5+1 warmup and 2,055+2) counted 100,905 synchronous readback completions.
The 64 full 32-row prompt turns spent 8.36 s in attention-side mixing,
13.95 s in attention/GDN, 1.42 s in injection, 26.11 s in FFN including
its mixer and 12.58 s in the per-layer embedding. Readback waits include
GPU work; do not add them to these times. No post-change count inferred.

One uninstrumented run per file, same 1,025 / 2,055 IDs +32. Up to 128
positions per resident turn, device-side mixer chains, dilated convolution
batches and coalesced half rows. Q8 also includes the earlier mapped-expert
and attention changes. Compare with the existing controls above, not a new
paired order.

| File · inputs | First text s | Elapsed s | Post-first ms/token | P95 SSE gap ms |
| --- | ---: | ---: | ---: | ---: |
| Q4 · 1,025 | 18.53 | 30.37 | 382 | 404 |
| Q4 · 2,055 | 31.58 | 46.25 | 473 | 540 |
| Q8 · 1,025 | 28.75 | 47.28 | 598 | 643 |
| Q8 · 2,055 | 54.67 | 74.47 | 639 | 685 |

Q4 2K first text fell 51%; post-first unchanged within 5 ms/token.
Both files reproduced previous ZG text; only Q4 agreed with llama.cpp.
Both still lost. Zero prefix hits or streamed matrices; 3,152 committed
tokens each. Peak RSS 695 / 711 MiB and sampled VRAM delta 36,693 /
62,963 MiB for Q4 / Q8. Both joined, exited 0 and returned to idle VRAM/KFD.
These runs precede reuse of the resident finite-check tiler: a 128 × 8,192
BF16 plane on Q8 exceeded the single-dispatch limit and split the mixer
into host-visible operations.

**Shared finite checks** · one Q8 rerun with the existing resident tiler
certifying the whole plane in bounded launches. Same inputs, outputs,
placement, zero cache hits and idle return. 1K / 2K first text 26.08 /
48.38 s, elapsed 44.41 / 68.03 s, post-first 591 / 634 ms, P95 gaps
637 / 678 ms. At 2K, 6.44 s less elapsed than the single-dispatch
version, still 20.24–20.92× the earlier llama.cpp runs. The remaining
gap includes 46.3 s before first text. No isolated decode gain claimed.

**Q8 attribution** · same 2,055+32 on `8933f209`. Device trace, seconds;
columns for kernels, copies and uncovered time partition client wall time.
Uncovered means no recorded device activity, not necessarily CPU compute.

| Phase | Wall | Kernels | Of which half rows | Copies | Uncovered |
| --- | ---: | ---: | ---: | ---: | ---: |
| To first text | 49.19 | 27.09 | 16.35 | 1.54 | 20.57 |
| Remaining 31 tokens | 20.27 | 9.51 | 8.26 | 0.11 | 10.65 |

The 30 linear-attention layers' 12,288-row BF16 projection alone took
11.67 s across 480 full prompt launches. Both responses finished before
the profiler intercepted shutdown; no clean exit or exact idle return
credited to this trace. A separate host probe (48.04 / 67.70 s, clean
exit and idle return) counted 17,073 upload barriers and as many readbacks
through first text, then 24,495 of each. 38.88 GB uploaded through first
text despite zero streamed matrices. Waits **include** device work; do not
add them to trace times. Both probes reproduced the uninstrumented text.

**Shared half rows** · tile both operands for wide dense BF16/F16 × FP32
without changing column order or rounding. One uninstrumented Q8 rerun
at 1K / 2K: 19.91 / 34.95 s first text, 37.99 / 54.83 s elapsed. Same
outputs, uncached, clean exit and idle return. The 2K gain came before
first text (−13.43 s); the remaining 31 tokens took 19.88 vs 19.66 s.

**64-token matrix batch** · one fresh ZG server per file. Same public
raw 1,025 / 2,055 +32 vs fastest retained llama.cpp. No prefix hits;
`length`, prior ZG text, neither file agreed with llama.cpp. Clean exits,
VRAM 272,351,232 B and KFD empty after each.

| File | Elapsed s · 1K | Elapsed s · 2K | First text s · 1K / 2K | Post-first ms/token · 1K / 2K | 2K excess s before / after first text |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ1 | 17.08 / 1.70 | 25.11 / 2.54 | 13.13 / 21.07 | 127 / 130 | 19.15 / 3.42 |
| Q8 | 28.44 / 2.26 | 39.67 / 3.25 | 16.25 / 27.33 | 393 / 398 | 25.24 / 11.18 |

**Single-flight window uploads and resident half bands** · Same public
workloads. Q8 initially took 20.11 / 30.67 s. After restoring the 32-channel
selector, against the fastest retained llama.cpp:

| File | Elapsed s · 1K | Elapsed s · 2K | First text s · 1K / 2K | Post-first ms/token · 1K / 2K | 2K excess s before / after first text |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4 | 16.59 / 1.77 | 25.82 / 2.56 | 12.56 / 21.63 | 130 / 135 | 19.82 / 3.44 |
| Q8 | 20.24 / 2.26 | 30.04 / 3.25 | 14.98 / 24.67 | 170 / 173 | 22.57 / 4.21 |

Q4 post-first fell from 473 to 135 ms/token at 2K. Same ZG replies; only
Q4 matched llama.cpp. No hits, `length`, clean exits and idle VRAM/KFD.
No isolated attribution.

## Resident GGUF on X2

The measurements below predate [ordinary 4K delivery](../plans/serving-and-speculation/TODO.md#serving-and-speculation)
and the [24-format packed path](../plans/cpu-gpu-optimization/TODO.md#cross-backend-optimization-reuse).
Those are correctness results, not new performance comparisons.

[Static HIP source hashes](../plans/model-execution/evidence/ROCM_HIP_LAUNCH_HASHES_2026-12-14.md):
uncached C1, original Qwen3.5 0.8B Q4_K_M / Q8_0, diagnostic capacity
2304. Standard 2,042+128 elapsed 8.949–9.088 / 14.831–14.886 s, down
15.5–17.7% / 12.6–15.9% against `3902917e`. Identical launch counts
and output IDs; still 7.124–7.268 / 12.536–12.588 s to first text.

[IQ grids and MXFP4](../plans/model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md):
one FFN up matrix per format in a local Qwen3.5 0.8B Q8_0 mix.
Standard 2,042+128 at diagnostic capacity 2304 took 17.675 s vs
llama.cpp HIP 1.048 s. Both delivered 128 tokens; text differed.
Not a comparison of individual formats.

[Mixed Q5_0/Q5_1](../plans/model-execution/evidence/ROCM_GGUF_Q5_2026-12-14.md):
local Qwen3.5 0.8B diagnostic. Standard 2,042+128 at diagnostic
capacity 2304 took 10.864 s vs llama.cpp HIP 0.944 s. Same file,
different continuations.

[Ternary diagnostics](../plans/model-execution/evidence/ROCM_GGUF_TERNARY_2026-12-14.md):
Qwen3.5 0.8B TQ1_0 / TQ2_0, same decoded values. Uncached C1
Standard (2,042+128, diagnostic 2304) took 10.778 / 9.968 s.
llama.cpp took 8.385 / 4.481 s with different continuations and all
186 ternary projections on CPU despite its 25/25 GPU offload report.

[Matrix prefill and vector decode](../plans/model-execution/evidence/ROCM_GGUF_MATRIX_2026-12-14.md):
original Qwen3.5 0.8B vs the eight-row build of `8613f504`.
Primary uncached C1 Standard at diagnostic capacity 2304: Q4_K_M
13.463 → 10.774 s; Q8_0 18.984 → 17.017 s. Same 128 IDs per file.
Across both run orders elapsed fell 16.5–20.0% / 10.4–11.9%.
First text still takes 8.718 / 14.684 s; same-file llama.cpp HIP
takes 0.911 / 1.121 s **total** with different continuations.
At ordinary capacity 512 the first Short after a 21-token warmup was
slower (1.474 → 1.873 / 3.361 → 3.490 s). At 2304 the immediate
uncached repeat was faster. The admitted tile arena grew by 950,272 bytes.

[Prompt rows and KV append](../plans/model-execution/evidence/ROCM_GGUF_PROMPT_ROWS_2026-12-14.md):
original 0.8B Q4_K_M / Q8_0, uncached C1 vs `e855bdf4`. Standard at
diagnostic capacity 2304: 17.077 → 13.463 s and 23.541 → 18.984 s.
Everyday elapsed fell 18.4% / 14.3%. One pair per file and prompt.
All 846 output IDs matched, including warmups. RMS took longer in the
122-token trace despite fewer launches; RoPE and KV took less.

[Ordered FP32 producers](../plans/model-execution/evidence/ROCM_GGUF_ORDERED_F32_2026-12-14.md):
Qwen3.5 0.8B vs `bcda5ffb`, uncached C1 at diagnostic capacity 2304.
One Standard pair per file: Q4_K_M 26.980 → 17.077 s; Q8_0
33.287 → 23.541 s. First text 14.638 / 20.483 s. Same 128 IDs,
1,565,802 fewer forward launches per request. Same-file llama.cpp
HIP 0.911 / 1.121 s with different continuations.

[Fused recurrence](../plans/model-execution/evidence/ROCM_GGUF_GDN_2026-12-14.md):
original Qwen3.5 0.8B vs `7a2856f4`, uncached C1, 2304 diagnostic
capacity. One Standard pair per file: 33.589 → 27.227 s Q4_K_M,
39.277 → 32.350 s Q8_0. First text 23.501 / 28.314 s. Per request:
1,049,490 fewer forward launches, exact 128 IDs against control.
Same-file llama.cpp HIP still much faster (0.932 / 1.059 s) with
different continuations. At ordinary capacity 512, warmed Short
elapsed fell 13.6% / 13.4%.

[Direct QK and PV](../plans/model-execution/evidence/ROCM_GGUF_DIRECT_ATTENTION_2026-12-14.md):
original Qwen3.5 0.8B vs tiled `fc7b0169`, uncached C1, 2304 diagnostic
capacity. Standard elapsed 60.639 → 37.928 s Q4_K_M, 68.700 → 38.694 s
Q8_0. First text 32.568 / 34.303 s. Same-file llama.cpp HIP took
0.914 / 1.059 s total; both delivered 128 tokens but the continuations
differed. One Standard pair per file. Everyday elapsed fell 38.7–42.4%
and 23.8–36.7% across both run orders. At the then-ordinary 512-token limit,
warmed Short elapsed fell 13.8% / 7.3%; Q8_0 cold warmup rose 3.9 s.
All 1,052 generated IDs matched the control, including warmups.

[Causal eight-position prefill](../plans/model-execution/evidence/ROCM_GGUF_PREFILL_2026-12-14.md):
Qwen3.5 0.8B vs `b9c0e0b9`, uncached C1, 2304 diagnostic capacity.
Standard elapsed 92.770 → 61.842 s Q4_K_M, 96.976 → 67.712 s Q8_0;
first text 86.137 → 55.860 s and 90.013 → 60.765 s. Everyday elapsed
fell 38.8% / 33.4%. One pair per cell; 646/646 IDs unchanged including
warmups. Cold warmups cost ~7.5 s more, post-first intervals mixed.
No new upstream comparison.

[Earlier packed HIP rows](../plans/model-execution/evidence/ROCM_PACKED_ROWS_2026-12-14.md):
original Qwen3.5 0.8B, uncached C1, 2304 diagnostic capacity, Standard
2042/128. Versus `2a8ca284`, Q4_K_M elapsed 106.972 → 90.744 s and
Q8_0 109.263 → 99.180 s. First text still 84.605 / 92.054 s;
that baseline processed prompts serially. One Standard pair per file. Everyday
elapsed fell 15.9–16.2% / 12.5% in both run orders. Short through
Standard including repeats and warmups: 824/824 IDs unchanged.
Earlier figures below predate this selection.

[Qwen3.5 0.8B, gfx1151](../plans/model-execution/evidence/ROCM_RESIDENT_GGUF_2026-12-14.md):
uncached C1 after the GDN fix: Short median 10.674 s Q8_0, 9.893 s
mixed Q4_0. Diagnostic 2304-capacity Everyday/Standard 53.936/108.157 s
Q8_0 and 51.918/103.499 s mixed. All 1,369 generated IDs including
warmups matched CPU. Ordinary GPU GGUF was then limited to 512.
Before the fix, staged → fused activation preparation reduced elapsed
7.8–10.8% on four Everyday/Standard pairs; no corrected staged retiming.
Same-file llama.cpp HIP is much faster; independent continuations differ.

[Original 0.8B Q4_K_M](../plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md):
Short 122/56 to EOS, 7.082 s median. Diagnostic Everyday 1016/73
to EOS, 50.871 s; Standard 2042/128, 108.508 s. Uncached C1,
419/419 IDs matched CPU. Different delivered lengths across files;
not a format speedup. Same-file llama.cpp HIP Standard 0.928 s,
34 common IDs; quality not matched.

[Mixed Q2_K/Q3_K diagnostic](../plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#mixed-q2_k-and-q3_k):
Short median 10.594 s; diagnostic Everyday/Standard 56.330/112.616 s.
All hit the 128-token limit with repetitive output. Same-file llama.cpp
HIP matched Everyday IDs in 0.695/0.716 s; Standard differed immediately.

[Q1_0 and Q2_0 diagnostics](../plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#q1_0-and-q2_0):
uncached C1 Standard 2042/128 took 100.508/118.680 s, of which
92.327/111.956 s to first token. Same-file llama.cpp HIP 0.785/0.815 s.
Different continuations; neither requantization produced useful text.

[IQ4_NL and IQ4_XS diagnostics](../plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#iq4_nl-and-iq4_xs):
Standard 2042/106 EOS and 2042/128 limit took 90.876/101.161 s,
85.673/94.267 s to first token. Same-file llama.cpp HIP TTFT
0.296/0.318 s; different continuations.

## Dynamic FP8 CPU diagnostic

[Qwen3.5 0.8B W8A8](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md):
Ryzen 7 5800H, four Rayon threads, A/B/B/A. All 150 projections
portable → AVX2+F16C median 93.267→26.668 ms. Separately, with
selected FP8 fixed, shared BF16 fast path cut short full-token
median 248.489→114.006 ms; exact logits and 42 final domains vs
unoptimized BF16. These timings predate the [Torch CPU correction](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-replay-and-recovery--16-dec).
Both short runs matched every ordered PyTorch logit and all 42 free-run
state domains. Separate `bmm` top-1 37/39.
[Longer CPU replay](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-context-and-state-fit--16-dec)
matched all 332,997,120 logits and 924 sampled domains. The 1,156-ID
root held 48,611,328 payload bytes. The subsequent [host admission
check](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#host-admission--16-dec) covered a short
replay, competing drafts, snapshots and final release, not a repeat
at 1,156. The 4,639-position ceiling is not admitted capacity. This
Ryzen lacks AMX-FP8 for vLLM CPU W8A8; W8A16 is not a substitute.
No CLI, serving or device result from those runs.

[Private SDK, ordered CPU prefill](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-cpu-prefill--24-dec):
at 2 GiB, 16 logical CPUs and four Rayon threads, the profiled
1,005 + 12 control took 140.93 → 58.00 s after streaming GDN
products and simplifying FP8 widening. One run per build. Full
1,984 + 64 delivery took 131.74 s unprofiled; the prior run hit
the 165 s limit. No public route.

[Eight-position prefill](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-qkv-and-eight-position-attention--26-dec):
2K/4K in 36.57/71.67 s. One unprofiled 8,128 + 64 request
completed in 155.45 s at 2 GiB; the profiled attempt timed out.
[Two concurrent 1,984 + 64 requests](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#concurrent-2k-delivery--26-dec)
matched isolated streams in 140.28 s with serial per-request prefill.
These are separate runs, not a matched speedup estimate.

## HIP window weight placement

X2 gfx1151, same Qwen4 UD-Q4_K_XL and uncached engineering prompt,
`serve --offline`, one worker and slot at 4,096 positions, 80 GiB device.
One HTTP stream per run: 2,082 prompt tokens, eight generated, same text
and length stop. Readiness is separate from request time. Device figures
are whole-device samples including 272,351,232 B idle, not lease totals.

| Placement | Ready (s) | First text (s) | Elapsed (s) | Peak VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Per-turn weight uploads | 26.04 | 1,688.79 | 1,722.90 | 1.30 |
| Resident, pooled | 51.05 | 359.94 | 366.08 | 43.19 |
| Resident, dedicated | 51.05 | 360.89 | 367.11 | 36.04 |

Host limits from live headroom: 10.5, 10.5 and 10.25 GiB respectively.
Resident weight leases: 36,760,508,116 B, no streamed matrices. Dedicated
pages saved 7.16 GiB of sampled peak vs pooled, not a latency gain. The two
resident requests added 96,552,438 and 103,028,418 B to process `rchar`,
including session setup and non-model reads. Not a transfer counter.

Assembled build with automatic device admission and 10.75 GiB host:
53.05 s ready, 360.59 s first text, 366.84 s elapsed. Same text, leases,
36.04 GiB peak and clean retirement. [Physical checks](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-shared-hip-weight-placement)
measure uploads separately. Host-managed activations and coefficients
remain. This compares implementations, not performance against llama.cpp.

## Split GGUF source access

[Verified windows](../plans/model-execution/evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md):
320 tensors, 800,881,920 bytes matched the approved Qwen3.5 0.8B Q8_0
original and upstream merge. A separate synthetic 11.52 GB lookup
member passed 262/262 reads. Both controls: 32 MiB reader budget,
zero retained after drop. Unscaled source controls only.

[Qwen4 lookup](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#source-and-lookup-controls):
256 exact Transformer diagnostic addresses and a separate synthetic
two-part Q4_0 gather. [Scaled PLE](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#scaled-lookup):
Q4_0 and F8_E4M3 matched 1,280 GGML words with a post-gather scalar.
[Bounded prompt gathers](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-prompt-gathers):
synthetic 17-token replay matched across three-token windows; a late
bad row rolled back. The 3,971-token span at published widths is
calculated, not a checkpoint run.
[QSA](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#causal-indexer)
matched 4,623 GGML Haswell score words on projected controls.
[Residual stack](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#residual-streams-and-experts):
13 synthetic tokens with attention/GDN substituted. Normalized routing
matched all eight GGML selected weights separately.
[Full CPU traversal](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#transactional-text-traversal):
272 synthetic logits within 1e-5 of the corrected sigmoid-gate
control; final logits bitwise equal after rollback and retry.
[Split prompt batches](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-prompt-batches):
34 synthetic tokens matched serial final logits with fewer window visits.
[Logical GGML prefill](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#logical-ggml-prefill):
17-token synthetic Q4_K expert replay matched across tile widths.
Selected masked PV and 7/8-row expert controls matched Haswell.
[Projection corrections](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#ggml-projection-corrections):
dense vs routed floats, Q4_0 without repack and 13 tiled K/IQ types
matched operator controls. No timing.
Native rank file matched the published digest and high-effort prompt.
[Bounded CPU generation](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-cpu-generation):
synthetic raw and framed prompts produced the same two byte tokens
under chunking and retry. Both stops and length checked separately.
[UTF-8 streaming](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-text-streaming):
8,523 deltas and flushes matched Node; 507 complete byte streams matched
tiktoken. [Paired snapshots](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#paired-cache-snapshots)
replayed synthetic generation after both input leases were dropped.
[Retained CPU state](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-state-admission):
8,192 and 16,387 positions admitted separately, 17 tokens exercised.
[Split dense projections](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-dense-projections):
scaled FP8 trunk and readout, Q8_0 indexer and scaled PLE matched
272/272 synthetic logit words. [Routed experts](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#routed-expert-scales)
also replayed exactly. Scalar, expert and row-by-expert factors matched
576/576 GGML CPU words.
[Qwen4 UD-Q4_K_XL on X2](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q4-text-composition):
912 tensors, native text binding, rollback and streaming. After BF16
and F16 corrections, 5- and 19-ID prompts matched six greedy decisions
and all 1,489,920 FP32 logits against llama.cpp Haswell. Longer case:
GDN matrices, convolution history, routed IDs, K/V appends and complete
pooled keys matched. [Multi-batch Q4](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#multi-batch-sparse-continuation):
corrected equal-probability expert ordering. All 20 readouts, 16
greedy decisions and 150 sparse selections matched through 2,066.
Fresh 2,083-ID prefill crossed the sparse cutoff within a batch;
all eight readouts matched through 2,090.
[Cross-tile expert dispatch](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#cross-tile-expert-dispatch)
cut full-request time from 484.8–485.9 to 302.8–303.2 s (about 38%)
in both orders on X2, including authentication, all eight selections
and release. Prefill improved; feedback was slightly slower.
[Private CPU preparation](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-cpu-preparation)
bound both approved snapshots on the scheduler host. [SDK tasks](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-task-lifecycle)
verified cancellation after first output, fresh retry and delivery after
shutdown. Host reservations returned to the shared thread baseline.
The [native framed answer](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#framed-natural-stop)
reached natural stop after 101 visible IDs.
Independent replay matched Haswell on 102 decisions
including 248046, all 25,328,640 FP32 logits and 454 bytes. Single
diagnostic through stop excluding setup: Rust 262.25 s vs Haswell
30.81 s. [Opt-in readout retention](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-cpu-readout)
saved 42.15 GB (12%) of logical feedback reads for 443 MB more host
reservation. Time through stop fell 4.6–12.5%, but physical reads rose
in both orders. No storage speedup claim. [Private SDK retention](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-readout-admission)
passed pressure refusal, retry and shutdown at 3 GiB. [Full-batch prefill](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#full-batch-retained-prefill)
matched the 542-ID frame continuation with 2.66 MiB left at the largest
sampled reservation, not a peak or concurrency guarantee.

[Q8 streamed CPU](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-text-composition)
matched Haswell on the same 27-ID frame through stop: 119 decisions,
29,550,080 FP32 logits and 534 bytes. Rust 385.54 s vs Haswell
64.85 s. Both Q4 and Q8 comparisons against Haswell through stop were
single diagnostic runs, not controlled benchmarks.
[Q8 private SDK](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-private-sdk)
rejected an oversized extent index before scanning, then passed streamed
generation and release at 3 GiB with 512 KiB chunks. No product admission.

## Packed GGUF CPU forward

[CPU prompt batching](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-prompt-batches)
reduced 131-token prefill from 3.60–3.62 to 2.26–2.27 s on Q4_K_M
and 4.55 to 3.41–3.42 s on Q8_0 with exact final logits and state.
[Four-column AVX2](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#native-cpu-matrix-prefill)
reduced prefill time by 9–16% / 27–31% versus batched dots in a separate
131-token comparison.

[Matrix–vector decode](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-matrix-vector-decode):
short four-thread Qwen3.5 0.8B forwards, median ms in both orders.
Q4_K_M 37.47–40.12 → 29.79–30.65 vs llama.cpp 20.01; Q8_0
45.98–46.01 → 35.55–36.39 vs 26.66. Exact Rust logits and state.

[Matched CPU sweep](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#tuned-cpu-comparison):
at 2,053 input IDs, tuned Qwen3.5 0.8B Q4_K_M / Q8_0 took
35.98 / 40.75 s to prefill vs 7.05 / 8.65 s in llama.cpp.
Mean decode was 60.0 / 73.6 ms vs 21.7 / 29.2 ms. Across 1K and
2K, prefill took 57–66% less time than the earlier Rust samples,
decode 12–35% less. Tuned prefill still took 3.76–5.11× as long as
llama.cpp, decode 1.96–2.76×. Direct calls, one sample each, varying
host load.
ReferenceV1 outputs differed in all four cases. At 1,029 IDs only
diagnostic Log1p matched serial llama.cpp on all 176 decisions
and full logit vectors.

[Grouped CPU attention](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-grouped-attention):
ReferenceV1 prefill took 23–44% less time at 1K/2K vs `2b09ef42`.
At 2,053 IDs, Q4_K_M took 24.71–24.96 s and Q8_0 28.79–29.49 s.
Both orders matched final Rust logits and state bitwise.

[Packed CPU projections](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#packed-cpu-projections):
on the same inputs vs `434d5da5`, differences at 1K were under 1%.
At 2K the first comparison and a repeat after desktop contention
showed 3.5–4.1% less time on Q8_0 and 0.2–1.2% less on Q4_K_M.
Q4_K_M regressed in the intervening contended run. Identical Rust
logits and state throughout; no new cross-engine comparison.

[CPU GDN heads](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-gdn-heads):
one local recurrent input scan, grouped RMS and four-tap convolution.
Keep serial head order by default. At 1K/2K, both originals matched
all final Rust logits and 42 state domains vs `e90331f0`. Competing
builds confounded timing; 2K Q8_0 was slower.

[Assembled CPU correctness](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#assembled-cpu-correctness):
at `c271ae43`, the same four ReferenceV1 greedy failures recurred on
identical prompt IDs. At 1K, Log1p matched serial llama.cpp on all
176 decisions and full vectors, but not its batched prefill. No new
timing conclusion under changing host load.

[GGML CPU default](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#ggml-cpu-default):
Log1p GDN, matrix PV and integer K-block reductions restored all
432 decisions including stops and 107,274,240 logits on both original
files at 1K/2K vs unmodified batched llama.cpp 1.1.1 Haswell.
Whole prompts and 31-token slices both matched bitwise.
ReferenceV1 checkpoints and GPU controls stay on vector math.
No endpoint, cross-engine state or general parity claim.

[CPU attention values](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-values):
Qwen3.5 0.8B, four threads, 16 one-token forwards. After competing CPU
load ended, ReferenceV1 medians fell 18.5–23.4% on Q4_K_M and
16.4–17.1% on Q8_0. About 37 / 46 ms vs llama.cpp 19 / 27 ms.
Identical Rust logits and final state. Synthetic 2,048-row value
reduction alone: 24.28–25.06 → 1.48–1.56 ms, 4,096 words exact.

[CPU source GDN](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-source-gdn):
Qwen3.5 0.8B, four threads, 16 one-token forwards. ReferenceV1 median
ms before → after: Q4_K_M 92.902 → 45.067, Q8_0 97.950 → 55.205.
Gains repeated in reverse order with identical Rust logits and final
state. llama.cpp: 18.736 / 26.921 ms. All 24 generated IDs matched,
not all ReferenceV1 logits.

[External scales](../plans/model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md):
108,862/108,862 CPU outputs matched GGML on dense NVFP4, F8_E4M3
and optionally scaled Q8_0. Derived projections, not a scaled model.
No device or checkpoint grant.

[GGML families](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md):
eight derived Qwen3.5 0.8B diagnostics, four Rayon threads on
Ryzen 7 5800H. Portable → selected median ms per short forward:
Q1_0 257.033→80.758, Q2_0 243.483→82.192, mixed Q2_K
339.045→86.562. Across all eight, 2.34–4.55× vs portable with
identical logits and final state. ReferenceV1 speed comparison;
separate Log1p sessions matched all independent short-trace logits
and generated tokens on these eight plus Q8_0 and Q4_K_M. Includes companion formats;
not an isolated kernel gain, quality or vendor speed comparison.

[Qwen3.5 0.8B K blocks and dedicated Q8](../plans/model-execution/evidence/CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md):
Ryzen 7 5800H, four Rayon threads, 16 aligned forwards per pass,
A/B/B/A. Portable → selected median ms: Q4_K_M 263.406→85.250,
Q8_0 222.520→97.039. Logits and 42 final domains identical to
portable. Same-activation GGML rows exact; ReferenceV1 full logits
differed from llama.cpp. Not a server or GPU benchmark.

[13 Dec comparison](../plans/model-execution/evidence/CPU_PACKED_QWEN_AND_FP8_2026-12-13.md):
Ryzen 7 5800H, four Rayon threads, mixed Qwen3.5 GGUFs. A/B/B/A
median per-forward ms: 0.8B 181.3→91.4; 2B 414.5→266.3. All logits
on eight steps and all 42 final state domains identical to portable.
Short decode only, not server throughput. SafeTensors FP8 code and
scaled operator checks do not establish trained-model performance.

## Native HIP prefix retention

[H8g direct export value](../plans/memory-and-streaming/evidence/ROCM_DIRECT_EXPORT_VALUE_2026-12-13.md):
mixed LRU revisit B 181→43 / 263→81ms, first F 351→315 / 659→617ms.
Extra demotion and two extra RAM hits requiring upload, earlier pool
growth, same work and sampled peak. Mixed FIFO two fewer demotions.
166/166 exact HTTP comparisons and all 13 gates. No throughput claim.

Original BF16 Qwen3.5 0.8B/2B; exact scoped Reference64 canonical
prefill and opt-in local tiers. Kernel campaign remains parked
(`6a0bf4eb`). [H8f optional SSD spill value](../plans/memory-and-streaming/evidence/ROCM_IDLE_BACKING_SPILL_VALUE_2026-12-13.md):
mixed LRU avoids a 121307136B write on both models. Demotions
7→4, RAM restores 3→1, SSD restores zero. Same peak 3936 occupied /
4644 allocated pages and model work. Revisit C and later hot F
faster; first F slower. FIFO, nearby and repeated 8K placements
unchanged. Full-cache spill still enables 48 pages and one vector
under pressure. 166/166 paired outputs and 58/58 reverse-order
replication exact, all 13 gates. No broad throughput claim.

Prior [H8e repeated idle RAM restore](../plans/memory-and-streaming/evidence/ROCM_REPEATED_IDLE_RESTORE_2026-12-13.md):
166/166 exact paired outputs and unchanged executed work vs H8c.
On eight repeated 8192-token hits, RAM uploads 8→2 per model.
Median TTFT on hits 3–8: 48.221→36.967ms (0.8B), 56.524→45.632ms
(2B). Occupied +768 pages / one vector, allocated pages unchanged,
allocated vectors +1, retained RAM −121784320B. Mixed FIFO/LRU
restores 5→3, shift/return F faster but one extra demotion and
shift X ~12ms slower. Nearby retains another checkpoint without a
later hit. No general throughput or UMA saving claim. All 13 gates.

Prior [H8c reuse-aware placement](../plans/memory-and-streaming/evidence/ROCM_TIER_PLACEMENT_VALUE_2026-12-13.md):

| Model/policy | Executed (equal) | Shift F TTFT old/new | Wall old/new |
|---|---:|---:|---:|
|0.8B lru|102237|51.799/32.48ms|80.570/80.356s|
|0.8B fifo|118621|50.69/33.013ms|88.859/88.694s|
|2B lru|101939|62.579/44.338ms|137.203/137.112s|
|2B fifo|118323|62.949/45.01ms|149.547/149.289s|

144/144 exact,144 new requests/six lifetimes. Mixed peak4608
unchanged, RAM2→5/SSD3→0 restores, final resident backing higher.
Rank-only58/58 negative retained, refined physical ranking and
original guards pass. Nearby8 work preserved. All13 final gates.
[H8d successive-admission screen](../plans/memory-and-streaming/evidence/ROCM_SUCCESSIVE_ADMISSION_SPILL_SCREEN_2026-12-13.md)
rejected: both models144/144 exact, all placement/work counters
unchanged, unused LRU spill remains. Physical guards/all13 pass;
no runtime change.

Prior [H8b survivor-aware placement](../plans/memory-and-streaming/evidence/ROCM_FULL_CACHE_PLACEMENT_2026-12-13.md):

| Model | Policy | Executed steps (old/new equal) | Wall old/new |
|---|---|---:|---:|
|0.8B|lru|102237|80.496/80.570s|
|0.8B|fifo|118621|88.526/88.859s|
|2B|lru|101939|136.850/137.203s|
|2B|fifo|118323|149.366/149.547s|

144/144 exact paired,144 new requests/six lifetimes; four real
full-cache arms,192 reusable pages/one vector, six restores exact.
Mixed6 peak4704→4608 occupied pages, same allocated peak, final
tiers6/0/0→4/1/1; actual RAM0→2 and SSD0→3 restores per arm.
Short-hot restore TTFT regresses; no net memory or throughput claim.
Nearby8 unchanged; all13 gates. H8c refines movement value.

Prior [H8a tier economics and nearby RAM](../plans/memory-and-streaming/evidence/ROCM_NEARBY_RAM_RESTORE_2026-12-13.md):

| Model | First E SSD/RAM TTFT | Repeated E SSD/resident TTFT | Executed old/new |
|---|---:|---:|---:|
|0.8B|144.258/78.601ms|141.089/37.176ms|43899/43963|
|2B|144.758/106.827ms|131.834/45.676ms|43679/43743|

Actual342 logits/114 states exact, original and new guards.
144/144 paired,230 requests/ten lifetimes. SSD restores3→1, RAM1→2;
occupied2412→3180 pages at E, disk242614272→121307136B.
No net memory/throughput claim. Mixed6 LRU/FIFO controls and
candidate LRU same work as resident, one short demotion/no restores.
H8b qualifies steady full-cache placement in measured scope.
All13 final-source gates passed, original defaults unchanged.

Prior [H7 aged protection](../plans/memory-and-streaming/evidence/ROCM_AGED_RECOMPUTE_RETENTION_2026-12-13.md):

| Model | First25 recompute/protected/aged steps | Full29 recompute/protected/aged steps | Full29 recompute/aged wall |
|---|---:|---:|---:|
|0.8B|71075/76195/68003|79773/91997/76701|70.444/68.688s|
|2B|70826/75946/67754|79475/91699/76403|120.550/118.735s|

232/232 exact,290 requests/ten lifetimes; all H6 controls unchanged.
Stale-pressure replay384→128; strict admission448→512 rejected.
Aged first25 -8192 vs H6, first25/full29 -3072 vs H5, peak
5376→4704 pages, hot F/G, A and X preserved; later D misses.
Explicit resident-only, unchanged defaults. All13 gate phases pass.
H8a qualifies a bounded tier restore choice; wider tier costs open.

Prior [H6 protected recompute](../plans/memory-and-streaming/evidence/ROCM_PROTECTED_RECOMPUTE_RETENTION_2026-12-13.md):

| Model | Full25 LRU/recompute/protected work | First21 recompute/protected work | Full25 recompute/protected wall |
|---|---:|---:|---:|
|0.8B|93539/71075/76195|69381/67333|61.808/63.450s|
|2B|93290/70826/75946|69135/67087|106.384/109.835s|

150/150 exact,200 requests/eight lifetimes; H5 controls unchanged.
Physical hot-short replay384→320; both models hot F2/F3 restored,
final16K A stays warm; peak occupied5376→4704 pages (84MiB).
Phase shift replays X8K, full25 +5120 steps vs recompute, -17344 vs
LRU. Explicit resident-only option, not default. H7 addresses the
phase-shift loss in its measured trace. All13 H6 gates passed.

Prior [H5 measured recompute policy](../plans/memory-and-streaming/evidence/ROCM_RECOMPUTE_RETENTION_2026-12-13.md):

| Model | FIFO/LRU/recompute steps | LRU/recompute wall | Final A LRU/recompute TTFT |
|---|---:|---:|---:|
|0.8B|109253/92869/69381|65.257/55.181s|8029.073/51.103ms|
|2B|109007/92623/69135|110.833/94.052s|12513.327/57.547ms|

Resident-only Reference64, same six entries and admitted capacity;
84/84 exact policy comparisons,126 requests/six lifetimes. Both models
save23488 steps vs LRU; peak occupied4704→5376 pages, no VRAM release
claim. Actual independent/shared/vector pressure replay254→254,
254→192,128→64. Short-hot F2/F3 regress: LRU hits become misses.
Keep explicit recompute, unchanged default. H6 addresses short-hot
losses in its measured scope; all H5 physical and13 phases passed.

Prior [H4 measured placement and pressure report](../plans/memory-and-streaming/evidence/ROCM_SIZE_AWARE_PLACEMENT_2026-12-13.md):

| Model | Mixed FIFO/LRU steps | Long revisit FIFO/LRU TTFT | Feasible spill trace wall old/new |
| --- | ---: | ---: | ---: |
| 0.8B | 58957/42573 | 7976.771/48.646ms | 26.951/27.183s |
| 2B | 58726/42342 | 13260.064/106.878ms | 44.516/44.666s |

Mixed26/26 and placement20/20 paired outputs exact; eight serving
lifetimes retire. Both models save16384 steps with LRU at equal mixed
capacity. Eight actual page-pressure arms: independent singleton costs320
vs254 replay tokens, shared ancestor192 vs254. Keep cold pressure
selection. Idle spill feasibility fix reduces occupied pages3168→2412
at equal six entries/work and budgets (94.5MiB available capacity);
host44613632→121874432B, SSD0→22216704B. Single-trace wall +0.86%/+0.34%;
not freed VRAM, net UMA saving or throughput gain. Both physical
guards and all13 final-source workspace phases pass.

Prior H3e conservative idle restore qualification:

| Model | Previous idle SSD TTFT | Nearby resident TTFT | Executed steps | SSD restores |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 146.828ms | 63.798ms | 132→196 | 1→0 |
| 2B | 160.356ms | 130.669ms | 74→138 | 1→0 |

Same actual HTTP prefix 8197 and shorter request8145, shared aligned8128.
Six entries, resident target2, RAM128MiB/SSD512MiB, context18432,
active/cohort8, device24GiB/host16GiB. 12/12 matched outputs exact,
188/188 full-logit and 68/68 all-state physical checks, real lifetime
guards and13/13 workspace phases. Single paired revisits; elapsed
0.8B1.795→1.701s, 2B1.795→2.163s. No statistical throughput or decode
gain claim. [Exact H3e report](../plans/memory-and-streaming/evidence/ROCM_CONSERVATIVE_TIER_SELECTOR_2026-12-13.md).

Prior [three-tier study](../plans/memory-and-streaming/evidence/ROCM_THREE_TIER_POLICY_2026-12-13.md):
60/60 paired exact outputs, 120 requests/12 retired lifetimes; LRU saves
8192 steps in measured serial trace, expiry remains lazy, mixed live
RAM promotion can refuse. [Competing tier costs](../plans/memory-and-streaming/evidence/ROCM_TIER_FRONTIER_COSTS_2026-12-13.md):
physical 8K/16320, 180/180 full logits, 60/60 all-state checks;
resident64 wins, SSD512+ wins in measured scopes. No general crossover.
No default change, broader 27B/CUDA/extended/cached-vLLM qualification.

## Kernel performance and workload comparison

- [Current numeric grid, normalization and recovered larger cells](../plans/model-execution/evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md)
  contains actual per-model C1/C8 tables, original prompt families and
  source-bound partial/refused cells. Its selected earlier runtime
  and later measured scopes are explicit; not a fresh H4 uncached run.
- [Real-workload baseline](../plans/model-execution/evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md),
  [physical 0.8B C8 attribution](../plans/model-execution/evidence/ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md)
  and [complete execution history](../plans/model-execution/evidence/PERFORMANCE_HISTORY.md)
  retain selected and rejected experiments and exact original
  measurements, not competing instructions to resume historical work.
- Example extended comparison: original 2B C1 61440:16384, actual61441
  input, natural stop5446/5687 ZG/vLLM output. TTFT55.619s/36.985s,
  elapsed285.577s/1139.935s, raw19.0697/4.9889 tok/s.
  Estimated equal-total-output ratio3.8279x; only vLLM normalized to
  actual5446, one request/provider. Native 24GiB device/20GiB host,
  context81920 and16MiB wire. No actual full16384 output or independent
  distribution claim. Other Short/Medium/Long results include
  substantial TTFT and aggregate performance deficits. Do not
  generalize a single extended win.
- CUDA and Vulkan: use their actual scoped source/lifecycle and
  measurement records in the [model execution TODO](../plans/model-execution/TODO.md)
  and [optimization TODO](../plans/cpu-gpu-optimization/TODO.md).
  A historical NVIDIA graph or vLLM run is not current A1 parity.

The [workload tool policy](../../tools/serve-workloads/README.md) owns
13 numeric profiles, original frozen corpus and natural EOS. Optimize
Medium/Long/Extended; Short fixed-cost diagnostics. Separate actual
raw rate, TTFT and token timing from estimated equal-output rate.
Use current exact-source matched cells, not superseded 47:3 rates.
Keep unsupported, partial, failed and unrun scopes explicit.

## Evidence by owner

- [Model execution evidence](../plans/model-execution/evidence/) —
  actual baseline/history, attribution, candidate measurements and
  retained source/test artifacts, including rejected variants.
- [Serving evidence](../plans/serving-and-speculation/evidence/) —
  exact scoped resident prefix, canonical arithmetic and historical
  reuse qualification; original [serving checklist](../plans/serving-and-speculation/TODO.md).
- [Memory evidence](../plans/memory-and-streaming/evidence/) —
  native host images, physical pool retirement, local tier transfers,
  guards, placement economics and conservative restore selection;
  [local tier design](../plans/memory-and-streaming/LOCAL_PREFIX_TIERS.md).
- [Retired context](../archive/2026-q4/RETIRED_CONTEXT.md) — exact
  historical Git references for older handoffs, duplicate snapshots,
  plans and status, not additional live reading requirements.
