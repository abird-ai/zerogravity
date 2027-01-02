# Model execution

**Current authority:** [plan queue](../TODO.md) and [implementation plan](../FULL_IMPLEMENTATION_PLAN.md)
set delivery order. Dated priority, continuation and status statements below
are historical evidence unless confirmed by the current selected scope; keep
all unfinished requirements and actual qualification limits.
Apply [fast-path composition](../pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md#fast-path-composition)
during integration. Rank matched losses by excess seconds, fix the largest
shared cost first and re-rank after each batch. Verify that affected existing
wins still select the intended path. Do not defer reuse until after correctness.
Serialize builds, transfers and model runs. Continue across signed checkpoints.

## Qwen execution matrix

[Roadmap and baselines](../FULL_IMPLEMENTATION_PLAN.md#qwen-cpu-and-rocm-performance-target) ·
[Public routes](../../../docs/MODELS.md#text-generation) ·
[Prior measurements](../../docs/CURRENT_BASELINE.md#four-model-comparison-scope)

Each cell tracks **implementation / correctness / public serving / performance**.
`run` = real execution, `hybrid` = full session with ROCm
forward arithmetic, resident numerical state and shared weight placement,
host-coordinated transfers, ID history and publication;
`part` = components or derived controls only;
`scope` = bounded real-source checks, `diag` = diagnostic only;
`yes` = specific public file/backend, `2K`/`4K`/`8K`/`16K+` = observed request history on that backend;
`gap` = prior comparison with losses or incomplete coverage. `–` means
missing or not established, never exempt. No cell has full competitive
coverage. Keep exact source variants separate within each quantization.

| Model | Backend | Original BF16 | GGUF Q8 | GGUF Q4 | GGUF Q2 | GGUF Q1 |
|---|---|---|---|---|---|---|
| Qwen3.5 0.8B | CPU | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap |
| Qwen3.5 0.8B | ROCm | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap |
| Qwen3.5 2B | CPU | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap |
| Qwen3.5 2B | ROCm | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap |
| Qwen3.8 27B | CPU | run/scope/yes/– | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/2K/gap | run/scope/16K+/gap |
| Qwen3.8 27B | ROCm | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap | run/scope/16K+/gap |
| Qwen4 35B-A3B | CPU | run/scope/yes/– | run/scope/2K/gap | run/scope/2K/gap | run/scope/2K/gap | run/scope/16K+/gap |
| Qwen4 35B-A3B | ROCm | hybrid/scope/yes/– | hybrid/scope/2K/gap | hybrid/scope/2K/gap | hybrid/scope/2K/gap | hybrid/scope/2K/gap |

- Matched serving comparisons in 37/40 cells: [original ROCm](../../docs/CURRENT_BASELINE.md#four-model-comparison-scope)
  through 27B, [original CPU](../../docs/CURRENT_BASELINE.md#original-bf16-cpu-serving-on-x2)
  at both small sizes and all 32 GGUF cells, including all 16
  [large GGUF](../../docs/CURRENT_BASELINE.md#large-gguf-serving-on-x2) paths.
  [27B CPU Q8](../../docs/CURRENT_BASELINE.md#qwen38-27b-cpu) finished
  2.27–2.45× / 2.17–2.26× faster than llama.cpp at 1K/2K +32 C1 with
  identical text in both storage-bound orders. Builds and host budgets
  differed between orders. Qwen4 Q4 CPU also beat a fresh control at
  both lengths (one order, different text, slower decode). Other large
  GGUF pairs trailed at both lengths.
  Qwen4 matched raw IDs, not templated
  controls. Exclude private Haswell timings and the mismatched raw frame.
  27B BF16 CPU lacks a fitting matched control. Qwen4 original needs
  a matching provider on both backends, not Exp. No ratio on failed
  length guards or incomplete streams.

- X2 [original CPU](../../docs/CURRENT_BASELINE.md#extended-original-bf16-cpu-serving):
  0.8B and 2B completed 8,197 and 16,386 +64 twice. Lost to fresh vLLM
  CPU; exclude 2B 8K +64 on finish reason, matched +32 instead.
  [27B IQ1](../../docs/CURRENT_BASELINE.md#qwen38-27b-iq1-extended-histories)
  completed 8,193 and 16,389 +32 on CPU and HIP. Lost to llama.cpp.
  [Windowed CPU Q4/Q8](../../docs/CURRENT_BASELINE.md#qwen38-27b-windowed-cpu-extended-histories)
  also served both lengths. Q4 replies matched; prefill outweighed faster
  decode. Q8 upstream interrupted at 16K; IQ2 CPU not run at these lengths.
  These are served histories, not independent state comparisons.

- [Shared prompt work](../../docs/CURRENT_BASELINE.md#shared-prompt-work):
  CPU eight-way grid and sixteen-way signed dot readers and grouped causal
  attention panels. Keep paired BF16 dots and the 32-input Q8 wave dormant:
  their selectors lost both C1 lengths on X2. Dense placement
  prefers more authenticated chunks covered within the same budget; no
  storage speed claim. X2 IQ2 0.8B and Q8 2B matched Haswell on 257+2;
  Qwen4 IQ1 all 248,320 logits at each of 32 steps from 1,025. Both
  small Q4 models passed chunking parity. Indexed BF16 matched 81 frontiers,
  42 domains and full logits, including unequal histories, cancellation,
  retry and release. All 24 HIP packed formats passed physical checks.
- **GGUF reader scheduling.** Keep logical GGML reductions, admitted row
  limits and physical reader groups separate. X2: 27B IQ1 fits 30 rows
  per plane; repeatedly splitting 16+8+4+2 left most prefill samples outside
  the paired reader. [Shared readers](../../../crates/zerogravity-cpu/src/source/batch.rs)
  align repeated tiles, without padding the tail or changing the reduction.
  Use the admitted stripe even when a routed group fits one tile. All
  248,320 logits exact vs Haswell: 27B IQ1 at 257 and after feedback;
  Qwen4 IQ1 at every step from 1,025 through 1,056.
  - X2 C1 +32, no hits, same replies vs earlier ZG runs. 27B IQ1 elapsed
    at 1,033 / 2,063 / 8,193: 72.94 / 140.66 / 553.85 → 40.50 / 73.27 /
    287.00 s. 8K first text 542.11 → 275.34 s; no request disk reads.
    Still 185 s behind llama.cpp, which returned different text. No new 16K.
  - Qwen4 IQ1 at 1,025 / 2,055: 47–48 / 81–83 → 41.41 / 76.51 s.
    One observation; host placement and storage traffic also vary. Both
    servers joined, exited 0 and returned to idle VRAM/KFD.
- **CPU routed prefill.** X2 Qwen4 UD-IQ1_M. At 2,055+32 the sampled
  control spent 26% of user CPU in worker stealing/epoch handling. Project
  independent experts on the same pool within one aggregate activation tile
  and at most 16 concurrent readers. Retire in dispatch order; rank order
  and the pending-row bound stay unchanged. Sampled first text 68.20 →
  52.67 s (11,008 → 11,264 MiB host). Four ~5 s gaps remained: only
  the caller was reading and authenticating lookup rows. Partition CPU
  gathers by authentication chunk, with admitted stacks, private decode
  rows, original verified reads and serial fallback under pressure.
  - Combined C1 at 11,008 MiB, 1,025 / 2,055 +32: first text 32.88 /
    65.73 → 15.71 / 32.32 s, elapsed 41.41 / 76.51 → 23.95 / 41.73 s;
    same replies. One pair, not a storage or decode claim. At 8,189+64
    first text 207.18 s, elapsed 227.87 s vs [older ZG 383–389 and
    llama.cpp 43–45](../../docs/CURRENT_BASELINE.md#iq1-cpu-concurrency-and-longer-histories)
    on the same body. Same ZG reply, different upstream text. The older
    comparison also predates reader alignment. No hits or new 16K timings.
  - 4 GiB replay: all 248,320 logits bit-exact against Haswell from
    1,025 through 1,056. Disconnect during 2,055-token HTTP prefill:
    no root committed, host delta only queue backing; 1,025+4 retry
    succeeded, workers joined and server exited 0.
- **Dense CPU windows.** X2 27B UD-Q4_K_M, C1 2,063+4, 11,008 MiB,
  same reply and 72.49 GB logical reads. First text / elapsed 128.93 /
  149.29 → 115.35 / 135.25 → 83.43 / 102.41 s. Storage reads varied
  (61 / 48 / 66 GB). The 97 Hz user CPU profiles showed:
  - Four-column IQ4_XS dominated the K fallback. Use the paired signed
    VNNI reader, widening the scale product to i32. K fallback 478 CPU s
    → 213 s paired IQ4_XS plus 13 s fallback, preserving block rounding.
  - Schedule admitted reader tiles together inside each weight window;
    retain one tile at a time when only a stripe is charged. Same paired
    arithmetic (~209 s IQ4_XS); Crossbeam epoch handle 140 → 9 CPU s.
    Affine K and IQ4_XS together now account for 68% of prefill user CPU.
  - 4 GiB replay: all 248,320 logits bit-exact vs Haswell at 257 and
    after feedback. Same [8,193+32](../../docs/CURRENT_BASELINE.md#qwen38-27b-windowed-cpu-extended-histories)
    body and reply, 10.5 GiB host: first text 561.44 → 366.95 s, total
    806.95 → 633.44 s vs llama.cpp 506.15 s. Post-first **worse**
    (245.51 → 266.49 s); storage reads 259 → 329 GB despite logical
    reads 560 → 542 GB. Historical comparison, not isolated attribution.
  - Shared reader recheck, 27B IQ1 1,033 / 2,063 +32: 40.14 / 73.65 s,
    no request disk reads, within 1% of 40.50 / 73.27 s.
- [HIP mapped batches](../../docs/CURRENT_BASELINE.md#qwen4-35b-a3b-rocm):
  select whole resident planes per activation; retain separate bindings
  across page boundaries. Share a completion barrier and sticky status.
  Batch consecutive pooled keys and causal suffixes with individual masks;
  score long ranked prefixes in parallel when scratch fits. Qwen4 Q4:
  descending, repeated and uneven expert selections matched separate dots;
  compact and preserved masks through 32K, tie/discard at 4,097 and 8,192
  groups, real layer state through 2,060. Independent CPU/HIP state at
  2,051 and exact logits/state after alternate discard at 2,052 and 2,053.
  Unknown completion during expert dispatch, pooled append or KV append
  prevented publication and fenced the provider through drop. Each fresh
  process returned to idle VRAM/KFD on exit. Still hybrid. Reduce host
  transfers across operators, not only weight IO.
- [Resident HIP turns](../../docs/CURRENT_BASELINE.md#qwen4-35b-a3b-rocm):
  reuse the resident program's bounded finite checks for whole planes;
  normalized stream projections and gates stay together through readback.
  Batch dilated convolution by lane and reuse contiguous half rows across
  inputs without changing the summation order. One active slot admits up
  to 128 resident or 32 streamed positions per turn; concurrent slots use
  eight. X2 Q4 and Q8 matched CPU state after 128+1 additional IDs at
  frontier 135; original BF16 at 14. All three matched state and all
  248,320 logits at 5 and 6, cancellation, retry and release. Q4 also
  passed with streamed weights and a refused third session. Unknown HIP
  projection completion blocked publication and kept the provider fenced
  after drop; process exit restored idle VRAM/KFD. At 2K +32 Q4 elapsed 79.22 → 46.25 s; Q8 500–510 → 68.03 s across the combined
  changes. Still 18× and 20–21× llama.cpp. Recheck IQ files before using
  historical timings to rank residual gaps. No across-model parity claim.
  All 13 private `scripts/check.sh` phases passed on A1, resuming
  interrupted phases at the host time limit.
- **Cooperative packed Q8.** [One kernel](../../../crates/zerogravity-gpu/src/hip/packed_rows.hip)
  shares each packed activation across up to four output channels on
  full gfx1151 waves. Keep four readers per subgroup, K order and per-dot
  certificates; odd heights and indexed planes never round up. All 24
  formats at 32/16/3/2/1 passed including Q8 odd/even and fault cases.
  2B Q8: 32 vs 17+15, decode and replay, 248,320 logits and 42 domains.
  27B Q8 tail control: 24 vs 17+7, same checks across 112 domains.
  - X2 C1 1,033 / 2,063, fresh servers, opposite A/B order by size.
    2B +64 elapsed 4.48 / 6.85 → 4.03 / 6.06 s; 27B +32 elapsed
    41.85 / 75.65 → 31.88 / 55.58 s. 27B first text 35.21 / 69.01 →
    25.22 / 48.95 s; no decode gain. At 8,193 +32, 27B elapsed 303.87
    → 220.00 s vs earlier llama.cpp 26.09 s. Same ZG replies, no hits,
    clean exits and idle VRAM/KFD.
  - Four-channel follow-up: CubeCL attributed 18.13 s of a 26.10 s
    instrumented 27B first text (1,033+4) to 15,872 two-channel launches.
    Load uniform scales once per wave. Finite Q8 half scales cannot
    overflow the dot; nonfinite scales always poison it. Check at output,
    retaining separate pack faults. All 24 formats passed again, including
    one/two/four channels, midpoint and nonfinite cases. Repeated 2B and
    27B splits, decode, stale refusal and replay above; 0.8B unknown
    completion fenced and unpublished. Resident Qwen4 Q8 matched CPU
    logits/state at 5/6 and state at 135. VRAM/KFD returned to idle.
  - [Uninstrumented 27B](../../docs/CURRENT_BASELINE.md#qwen38-27b-rocm)
    at 1,033 / 2,063 / 8,193 +32: 24.43 / 40.52 / 158.75 s.
    2B +64: 3.66 / 5.21 s. Qwen4 Q8 +32 at 1,025 / 2,055:
    30.00 / 43.05 s, mixed vs 29.84 / 43.62. No decode claim.
  - Four-channel launches still accounted for 10.47 s (15,871 after
    compilation) in a 1,033 +4 profile, first text 18.37 s. Share each
    activation across eight channels on complete panels. Repeated all
    24 formats with partial workgroups, midpoint and fault checks; dense
    splits, state, decode, stale refusal, replay, uncertain completion
    and resident Qwen4 as above. Idle VRAM/KFD restored after each run.
  - Eight-channel C1 at 1,033 / 2,063 / 8,193 +32 elapsed 23.66 /
    38.91 / 152.76 s, same replies. 2B +64 3.63 / 5.15 s. Qwen4 Q8 +32
    30.20 / 43.72 s, 0.7–1.6% slower in one observation; the larger
    dense-model gains favor keeping the shared selector.
- **Resident rank reduction.** [Grouped SwiGLU](../../../crates/zerogravity-gpu/src/resident_program/window_projection/swiglu.rs)
  writes disjoint down views of one charged plane. Consume them in original
  token/rank order before readback, with one sticky word and completion.
  Only a preflight decline permits the separate path. X2 resident Q8 and
  Q4: reversed expert order exact vs separate operations, duplicate slots
  refused before upload. Q8 state exact through 135; streamed Q4 through
  14 under pressure. Both matched CPU state and every logit at 5/6.
  Q4 unknown SwiGLU completion fenced both sessions through provider drop.
  C1 Q8 +32 at 1,025 / 2,055: 32.67 / 46.24 → 30.70 / 44.10 s on
  the same wide-panel and metadata-cache worktree. Single-wave half rows
  alone then measured 30.02 / 44.12 s (small post-first gain, neutral 2K
  total); including paired Q8, 29.84 / 43.62 s. No prefix hits, same
  replies, clean exits, VRAM/KFD restored. Still hybrid: mixed rows, router
  choices and the shared branch cross the host; not parity with llama.cpp.
- **CPU IQ1 folding.** 27B 2,063+4, 97 Hz user CPU: 81% in paired
  grid readers, including 35% IQ1_S and 14% IQ1_M plus 3% unpacking M.
  For both, map each odd scaled weight `w` to `(w + 135)/2`. One unsigned
  VNNI dot now includes the shift and scale; restore `2*dot - 135*sum(x)`
  in i32 before the original FP32 operations. One extra vector per block
  inside the existing reader budget. X2 extreme codes, Haswell dots and
  all 248,320 logits exact at 257 and after feedback on 2B and 27B.
  [27B elapsed](../../docs/CURRENT_BASELINE.md#qwen38-27b-cpu) at
  1,033 / 2,063 / 8,193 +32: 36.60 / 66.75 / 264.45 s, down 8–9%.
  Qwen4 IQ1 1,025 / 2,055 +32: 24.05 / 41.45 s, essentially unchanged.
- **Sparse CPU reads.** Qwen4 IQ1 at 8,189+64 requested 164 GB;
  repeated 5 s intervals with 4–6 active cores and 5–6 GB disk reads.
  Prefer 128 or 256 KiB authentication chunks when each shard manifest
  fits and extent accounting leaves at least a quarter of metadata for
  other uses. No change to actual admission, verification, original or HIP
  loading. At 11,008 MiB, 512 → 128 KiB, one pair per length:
  - Elapsed 24.05 / 41.45 / 220.28 → 22.77 / 36.27 / 202.77 s;
    requested 26 / 42 / 164 → 12 / 19 / 73 GB. Storage reads also varied.
    Same replies. 4 GiB Haswell replay exact at every frontier 1,025–1,056
    with both layouts. Disconnect during 2K prefill left no committed root;
    1,025+4 retry succeeded, only 17,818 B queue backing remained.
  - [Qwen4 Q4 CPU](../../docs/CURRENT_BASELINE.md#qwen4-35b-a3b-cpu)
    at 1,025 / 2,055 +32: 256 KiB elapsed 48.21 / 64.96 s vs fresh
    llama.cpp 63.75 / 94.47 s and earlier ZG 54.98 / 75.05 s. Faster
    first text outweighed slower decode. One pair, different upstream
    replies; storage reads varied. No Q4 8K claim.
- **Selected CPU attention.** Qwen4 IQ1, 8,189 +4, 97 Hz user CPU:
  the caller spent ~32 s in serial PV and ~17 s in masked softmax before
  counting scalar math helpers. Enter the existing pool once for QK,
  normalization and PV. Reuse dense exponentiation and four-sibling value
  strips; restore absolute lanes for both reductions. X2 selected vs
  masked and serial vs grouped exact. With 4 GiB, all 248,320 logits
  matched Haswell at 2,055–2,058, beyond the first sparse mask at 2,052.
  - X2 [C1 IQ1](../../docs/CURRENT_BASELINE.md#qwen4-35b-a3b-cpu):
    at 8,189 +64 first text 188.45 → 132.16 s, elapsed 202.77 → 145.42 s.
    Same reply, 73 GB logical and ~25 GB storage reads both. Mixed at
    1,025 / 2,055 +32: elapsed 22.38 / 36.53 s. No hits, clean exits.
- **Grid lookup.** After folding, 27B IQ1 at 2,063+4 still spent 46%
  of sampled user CPU in IQ1 and 25% in IQ2_XXS. Keep the codec's four
  IQ1 indices together for AVX2 gather in the VNNI reader. Expand four
  XXS sign masks with one parity fold. X2 extreme lanes and Haswell dots
  passed. 2B and 27B: all logits exact at 257 and after feedback.
  [27B elapsed](../../docs/CURRENT_BASELINE.md#qwen38-27b-cpu) at
  1,033 / 2,063 / 8,193 +32: 32.47 / 59.48 / 234.08 s, down 11–12%.
  No request disk reads, no hits, unchanged ZG replies and exits 0.
  - At 2,063 +4, paired grid readers still accounted for ~80% of user
    CPU. Decode a group once for two independent VNNI bands. Join direct
    bands only when already admitted together and both fit individually.
    Both bands exact against portable dots, 2B and 27B matched Haswell
    at 257 and after feedback. Same 27B prompts +32: 30.94 / 56.55 /
    221.12 s, first text 24.50 / 49.59 / 210.17 s, unchanged ZG text.
    Assembled Qwen4 IQ1: 8,189 +64 in 144.24 s (130.35 first text),
    all Haswell logits exact at 2,055–2,058. Live 2K disconnect during
    prefill committed nothing, 1,025 +4 retry succeeded. Only queue
    backing remained; workers joined, server exited 0.
- **CPU matrix panels.** On X2, 72% of sampled 27B IQ1 user CPU at
  16,389 +32 remained in the paired grid dots. Transpose each admitted
  band for one input per lane. Reuse each activation across four output
  rows, each decoded block across 16 or 32 inputs. Shared direct and
  windowed IQ1_S/M, IQ2/3_XXS, IQ4_XS, Q4/5_K. Keep integer corrections,
  FP32 order and the same pack/stripe budget. Four rows alone saved only
  ~1% at 1K/2K on IQ1; vectorize the entire control stream and pair bands
  by actual pack size, not a second F32 input copy.
  - X2 C1: [27B IQ1](../../docs/CURRENT_BASELINE.md#qwen38-27b-cpu)
    1,033 / 2,063 +32 elapsed 30.94 / 56.55 → 24.73 / 44.36 s.
    2B Q4 +64: 2.54–2.65 / 4.31–4.35 → 2.30 / 3.79 s. Both still
    trail llama.cpp. [Qwen4 Q4](../../docs/CURRENT_BASELINE.md#qwen4-35b-a3b-cpu)
    1,025 / 2,055 +32: 45.83 / 67.33 s, mixed vs 48.21 / 64.96,
    still faster overall than 63.75 / 94.47 upstream. No decode win.
  - X2: Haswell packed dots, tails, extreme products. All 248,320 logits
    exact on 0.8B Q4, 2B and 27B IQ1 at 257 and after feedback, Qwen4
    IQ1 at every step from 1,025 to 1,056. Real atomic failure and
    cancellation, 0.8B Q4 HTTP four active plus one pending, 429 and
    disconnect passed. Four survivors matched isolation, only 17,818 B
    queue backing retained. Same ZG replies, no hits, clean exits.
  - 16,389 +32, 10 GiB: 27B IQ1 first text 492.82 → 398.73 s,
    elapsed 512.83 → 418.32 s vs 227.04 s upstream. Same ZG text.
    X2 idle 272,351,232 B VRAM, KFD empty.
  - Before panels: all 13 private-network `scripts/check.sh` phases
    passed with eight-channel Q8, two-band grid readers and grouped
    selected attention. Restarted capped phases from their beginnings.
    X2 servers exited 0; back at 274,448,384 B idle VRAM, KFD empty.
- **Shared panels.** HIP K/grid waves, shared correction sums and sibling
  packs; CPU VNNI matrix coverage, output stripes and activation reuse.
  [27B HIP](../../docs/CURRENT_BASELINE.md#qwen38-27b-rocm) lost all six
  requests to llama.cpp. Do not restart the stopped profiler or queued sweep.
  - X2 HIP: 24 formats, 128 packed cases. 0.8B Q4 and 2B IQ1 full 32 vs
    17+15, 27B Q4 tail 24 vs 17+7: all 248,320 logits and state domains
    exact, replay and release passed. Qwen4 IQ1 projected vs HIP reference,
    resident SwiGLU, unknown-completion fencing, 27B upload fault and
    0.8B width-four cohort checked.
  - X2 CPU: packed controls and extreme products; all logits matched
    Haswell for 0.8B Q4, 2B and 27B IQ1 at 257 and after feedback, Qwen4
    IQ1 at 1,025–1,056. Four active plus one queued, 429, disconnect,
    survivors matched isolation; only 17,818 B queue backing remained.
  - [CPU timings](../../docs/CURRENT_BASELINE.md#qwen38-27b-cpu): 27B IQ1
    8,193 +32 took 162.30 vs 101.65 s, 54.40 / 6.25 s excess before / after
    first text. All six 1K/2K IQ1/IQ2 and routed IQ1 requests also trailed.
- **Wide matrix prefill — qualified in scope; performance open.**
  - llama.cpp `ggml-cuda/mmq.cu`, `mmq.cuh`, `mmq-config-rdna3-5.cuh`:
    choose matrix vs vector work by shape; stage both operands. The
    512-token microbatch is not the matrix tile. CPU `tiled.cpp` and
    `tiled-kernel.cpp`: sweep an output window per K block, keep eight
    VNNI chains and compute minima outside the byte-dot register set.
    Source review, not per-kernel attribution.
  - [Shared HIP lowering](../../../crates/zerogravity-gpu/src/hip/packed_matrix.hip):
    Q2–6_K, IQ4_XS and IQ1–3 integer WMMA, separate ReferenceV1 lanes
    with original Q8_K, corrections, FP32 order and status. Four-block
    Q8_0/IQ4_NL byte dots; in-block decode scales. Wave packing and DPP
    reductions; narrow, mapped and decode use the same owner. Up to 128
    admitted prompt rows, 32 with competing slots. Reuse 32 attention
    scratch rows and the live padded pitch. Ordered KV, GDN and convolution.
    Parallel RMS only with a rounding proof, serial otherwise.
  - [27B HIP](../../docs/CURRENT_BASELINE.md#qwen38-27b-rocm): 64-input
    reuse, 2,063+32 Q4 20.29 vs 8.08 s, IQ1 16.86 vs 7.22, IQ2 17.18 vs
    7.25. No 1K/2K win including 2B Q8 and 0.8B Q4 +64. Wider channel
    and query reuse regressed Q8. Keep the 64-channel primitive dormant;
    select 32 with up to eight queries. No speculative register copies
    (spills). [Q8](../../docs/CURRENT_BASELINE.md#qwen38-27b-hip-extended-histories)
    1K/2K/8K recovered to 18.41 / 28.85 / 107.70 vs 7.08 / 9.83 / 26.09 s;
    16K 660.09 → 246.40 vs 50.16 s. Excess before first text 79.12 s at
    8K, 190.65 s at 16K. Same ZG text, clean release.
  - [Window turns](../../../crates/zerogravity-gpu/src/resident_program/window_projection/physical.rs):
    fresh whole-lease writes and launches on one checked submission. Keep
    persistent initialization separate. Interleave resident half projections
    on transfer, not lookups. [Routed 2K](../../docs/CURRENT_BASELINE.md#qwen4-35b-a3b-rocm):
    Q8 39.67 → 30.04 vs 3.25 s, Q4 46.25 → 25.82 vs 2.56 s. Only Q4
    matched upstream text. Shared and routed SwiGLU exact, CPU/HIP
    state and logits exact at 5/6, state exact at 135. IQ1 recurrence and
    Q4 SwiGLU unknown completion fenced through provider drop.
  - [CPU matrix](../../../crates/zerogravity-cpu/src/source/quantization/avx2/matrix.rs):
    reuse full bands of ragged prompts, including streamed stripes. Share
    VNNI factors and bias corrections. Neither short chains nor 16-output
    windows improved the five public IQ1/IQ2 samples. Retain the window
    primitive. Four outputs across K, one dispatch per stripe, contiguous
    stores: IQ1 8K 164.45 vs 101.65 s, 56.14 s excess before first text.
    Faster than 16 outputs, not the earlier 162.30 s. HIP: separate LDS
    writes, share ordered FMA, emit only the selected FP32 attention
    entry. A1 release CPU: 169 passed, including ragged Haswell windows
    and extreme products. X2 HIP: 148 packed cases (24 formats), ordered
    rows, 2B Q8/IQ1 and 0.8B Q4 exact over 128 vs 17+111, 248,320 logits
    and 42 domains, decode, stale refusal, restore and replay. Qwen4 IQ1
    GGML/Haswell and HIP/reference exact at both steps. CPU matched every
    Haswell logit at both dense IQ1/Q4 steps and all 32 routed decisions.
    Idle VRAM/KFD.
  - A1: all 13 private-network `scripts/check.sh` phases passed in bounded
    groups. Rechecked source/GPU after sharing the 32-row turn constant.
  - Follow the [batching rule](../../../AGENTS.md#production-code-and-qualification-support);
    compare matched TTFT, decode and elapsed, not just kernel savings.
- X2 mixed serving, 0.8B: four active plus one queued, overflow 429,
  one live disconnect. All four survivors matched isolation (1,028+64,
  15+32, 19+16, 5+2). Q4 HIP and original CPU published cohorts. CPU
  Q4 rejects GPU limits; independent requests passed with 65+16 in the
  third slot. Only 17,818 B queue backing remained; all exited 0.

- [Indexed BF16 CPU](../../docs/CURRENT_BASELINE.md#indexed-cpu-readout-and-peer-prefill):
  reuse grouped value loads and publish admitted KV suffixes on readout;
  private verification still requires complete domains. Stage prompt
  windows for resident peers when the host budget covers each slot.
  X2: active 1 and 2, unequal 1/512 pair vs singleton after refusal and
  cancelled publication, 81 tiled/serial frontiers, 42 domains and all
  248,320 final logits exact. Retry, stop and release to 16,001,819 B.
  Four active plus one queued on each small model: overflow 429, live
  cancellation, 1,028+64, 15+32, 19+16 and 5+2 identical to isolation.
  Faster 8K/16K C1 and 1K C2 vs `0b8bea5f`, not a vLLM win.
  All 13 private `scripts/check.sh` phases passed, resuming at CPU,
  SDK, native protocol and native UI after local time limits.

- 40/40 have real execution, including [five hybrid Qwen4 cells](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-token-addressing-and-gdn-coefficients);
  40/40 have [ordinary `run` and `serve`](../serving-and-speculation/TODO.md#serving-and-speculation)
  on specific source/backend pairs. The implementation pass includes
  representative real numerical, serving, resource and physical checks
  below. This is not universal workload, quality or all-resident coverage.
- [Same-file comparisons](../../docs/CURRENT_BASELINE.md#follow-up-same-file-serving):
  both small Q8_0 and Q4_K_M files trailed llama.cpp at C1 1K/2K +64
  on CPU and gfx1151. Rechecked 0.8B Q4 after the prompt optimizations.
  [UD-IQ2_XXS and UD-Q2_K_XL](../../docs/CURRENT_BASELINE.md#two-bit-same-file-serving)
  and [IQ1_M and Q1_0](../../docs/CURRENT_BASELINE.md#one-bit-same-file-serving)
  initially lost all 32 further C1 comparisons. [Q1_0 CPU rerun](../../docs/CURRENT_BASELINE.md#cpu-one-bit-and-vector-readout):
  elapsed wins in both orders on 2B and at 2K on 0.8B. 0.8B at 1K split.
  Identical text but slower post-first. No fully competitive cell.
- [HIP dense attention tiles](../../docs/CURRENT_BASELINE.md#hip-dense-attention-tiles):
  share each key and value across four prompt rows, preserve each row's
  causal padding, certify KV at the append instead of rescanning. 27B IQ1
  16K +32 elapsed 1,172–1,173 → 458–460 s; same replies. Q8, Q4 and
  IQ2 also served [both longer histories](../../docs/CURRENT_BASELINE.md#qwen38-27b-hip-extended-histories).
  Still slower than llama.cpp at both lengths on all four files.
  - X2: 256-boundary signed zero, partial columns, poisoned copied KV
    vs unused suffix and sticky status. Real 0.8B Q4/2B Q8 and 27B Q4
    split/restore/replay exact, 42/112 domains, all 248,320 logits.
    Q1_0 at 16,640 matched retained CPU ReferenceV1. Qwen4 projected
    Q4 matched CPU at 5/6 and duplicate-row state through 14.
  - C2/4/8 cohorts matched both steps. Interrupted cohort fenced,
    unpublished. Healthy and unknown completion checks passed. Four active
    plus one pending, HTTP 429, cancellation and four survivors identical
    to isolation. 17,818 B queue backing; VRAM/KFD restored.
  - All 13 isolated `scripts/check.sh` phases passed, resuming at CPU,
    serving and acquisition after local timeouts.
- [HIP packed prompts](../../docs/CURRENT_BASELINE.md#qwen38-27b-rocm):
  gfx1151, 27B Q4 17+7 vs 24 matched all 248,320 logits and 112 state
  domains. Stale refusal, replay, 2/4/8-row cohorts and unpublished
  fenced interruption passed. Q4 and Q8 1K/2K output text unchanged.
  [Qwen4 grouped experts](../../docs/CURRENT_BASELINE.md#qwen4-35b-a3b-rocm):
  full-tile SwiGLU matched separate HIP operations on all five sources.
  Unequal rows, repeated reads, vector interval rejection, projected
  sessions, cancellation, constrained Q4 streaming and interruption
  passed. Unknown completion stayed fenced after drop. Q4 HTTP with
  32K slots repeated overload and both disconnects; 33+2 and 5+2
  survived. Separate C1 1,025 / 2,055 +32 matched previous ZG and
  llama.cpp text. All physical runs retired to 272,351,232 B, KFD empty.
- **Qwen4 CPU GGML** · X2, UD-Q4_K_XL, 4 GiB. Whole logical
  microbatches reuse admitted projections across reader stripes; retained
  2,013,316,584 B including directories. On both raw serving prompts,
  all 248,320 logits matched llama.cpp Haswell bitwise at each of two
  decisions: 1,025 → 760 → 1822 and 2,055 → 332 → 6008. Host charges
  returned to baseline. F32 KV, no flash, repacking or GPU offload;
  not the default llama-server arithmetic or a full response comparison.
- **Qwen4 CPU routed weights** · X2. The [placement directory](../../../crates/zerogravity-artifacts/src/source_weights/tensor_window/projection.rs)
  charges complete expert planes after dense operands. Active slots share
  immutable tiles, not session state. A partial cache miss can borrow the
  last complete verified extent on the same descriptor, with both stamp
  checks and full destination admission. No changed scale or digest policy.
  [Two CPU passes](../../docs/CURRENT_BASELINE.md#qwen4-35b-a3b-cpu)
  reduced elapsed at both lengths on all four files; more RAM, still
  behind llama.cpp. [IQ1](../../docs/CURRENT_BASELINE.md#iq1-cpu-concurrency-and-longer-histories)
  completed 8,189 and 16,378 +64 twice and C1–C8 at 1K +32. Sharing
  weights halved C2/C3 elapsed at higher RSS. Stable ZG text, large
  stream gaps from C6. IQ1 1,025 +32 matched **all** Haswell logits at each
  decision and both prior CPU streams after decoding. Q4 2,055 +2 and
  IQ2 5+2 exact again. Same F32-KV controls, 4 GiB. Public IQ1 `run`:
  5+2 ` Paris.`. Q4 HTTP: both queue refusals, pending replacement,
  active cancellation, 33+2 and 5+2, workers joined. Q8 SDK at 3 GiB:
  both 2,079 and 2,051 prompts live; 54 and 79 tokens through natural
  stop, expected StateRoot and TaskCoordinator answers, charges released.
  Constrained Q4 and resident IQ1 HIP matched CPU Reference state and all
  logits at 5 and 6, state through 14. Unknown Q4 SwiGLU completion stayed
  fenced after drop. All runs retired to 272,351,232 B VRAM, KFD empty.
  All 13 private-network gate phases passed with bounded resumption.
- **Qwen4 HIP prompt banks** · X2. Even recurrent prefixes use both
  private planes; cancelled rewrites invalidate both and preserve the root.
  Dense queries share consecutive RoPE and causal KV reads, split at
  scalar padding boundaries. Cross-32 replay exact; compact and preserved
  masks exact through 32,768. BF16 and four GGUFs matched CPU vector
  state and all 248,320 logits at 5 and 6, including constrained Q4.
  A new Q4 HIP prefill matched independent CPU state through 2,051;
  abandoned group closure left the root intact. All logits and state
  matched at 2,052 and 2,053 (next 369 and 524). Interrupted convolution,
  recurrence and KV writes refused publication and stayed fenced after
  drop. All 14 cases returned to 272,351,232 B VRAM with no KFD clients.
  SDK interleaving and HTTP passed. Public CPU (3,072 slots) and HIP
  (32,768 slots) each rejected both overloads, freed a disconnected
  pending slot, handled active disconnect, finished 33+2 and 5+2 and
  joined workers. [Q4 reruns](../../docs/CURRENT_BASELINE.md#qwen4-35b-a3b-cpu)
  retained both ZG replies per backend; CPU and HIP still trail llama.cpp.
  All 13 private-network check phases passed with bounded resumption.
  The PTY fixture now drains on cancellation; a fresh child exited 0 on
  parent interruption. The prior disconnected child was not force-stopped.
- [27B CPU window scans](../../docs/CURRENT_BASELINE.md#qwen38-27b-cpu):
  X2, 4 GiB replay. Retained 717,217,768 B Q4 or 717,022,704 B Q8
  including directories. Q4 513 inputs (512 + 1) and Q8 65 inputs
  matched every llama.cpp Haswell logit at both decisions, including
  greedy feedback. Q4 129 inputs: 3,932 window-cache visits vs 10,904
  with 9 MiB left. Same logits and state; refused partial placement
  released all charges. Public Q4 1,033 / 2,063 +32 kept both replies,
  elapsed 825.73 → 254.65 / 1,296.77 → 321.14 s with more host RAM.
  Both still behind the measured llama.cpp pair. At 4 GiB, shared CPU
  serving rejected overload, handled disconnect, finished 33+2 and 5+2
  and joined workers. All 13 private check phases passed on resumption;
  an interrupted portable UI test left a child spinning on PTY closure.
- [27B GGUF](#execution-foundations): CPU and ROCm `run` and `serve` on
  Unsloth UD-IQ1_M and UD-IQ2_XXS. Both commands also ran complete cached
  UD-Q4_K_M and Q8_0 at 4 GiB host. All four matched llama.cpp 1.1.1
  Haswell CPU bitwise for 248,320 logits at each decision on `The capital
  of France is` (five IDs, independent greedy continuation `11751, 13`).
  Both low-bit files also matched through EOG on the 19-token one-word
  instruction (`57590, 248046`). Q4 and Q8 also matched both complete
  logit vectors on a 65-token prompt (`30 + 30 + 5` Rust turns versus
  one Haswell batch), including independent feedback. F32 KV, no flash,
  repacking, BLAS or offload. No independent long-history or internal-state
  claim.
- [Indexed CPU BF16](#execution-foundations): ordinary Linux `run` and
  `serve` on 0.8B, 2B and 27B. At 27B the product uses mixed Torch
  windows, not the reference decoder. Independent HF coverage: two
  teacher-forced and 18 natural positions. State at 8 and 16, state
  and logits at 17 and 18. Not a long-history comparison.
- [CPU GGUF](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md): 0.8B Q8_0/Q4_K_M,
  2B Q8_0 and mixed Q4_0. Public Q4 does not imply all Q4 mixes. The
  [Qwen4 CPU checks](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#original-and-split-cpu-execution)
  cover original BF16 and split UD-Q8_K_XL, UD-Q4_K_XL, UD-IQ2_XXS and
  UD-IQ1_M. [Both IQ sources](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-low-bit-arithmetic-controls)
  matched all Haswell logits at 5+2 with GGML arithmetic, and HIP
  matched CPU Reference. Timings vs Haswell are not matched serving.
- [Admitted CPU replay](../../../crates/zerogravity/tests/qwen_real_model.rs), X2:
  on the same 19-token instruction as Q1, all 248,320 logits at every
  decision matched same-file llama.cpp 1.1.1 Haswell. At 2B, Q4_K_M,
  UD-IQ2_XXS and UD-Q2_K_XL each selected `57590, 248046` (EOG).
  At 0.8B, UD-Q2_K_XL added 13 before EOG; UD-IQ2_XXS reopened thinking
  (248068) and exhausted eight tokens without answering on both engines.
  The poor answer reproduces independently, not an accuracy guarantee.
- [Public GGUF serving](../serving-and-speculation/TODO.md#serving-and-speculation):
  both small sizes through 16K+ on Q8_0, Q4_K_M, UD-IQ2_XXS, UD-Q2_K_XL,
  Q1_0 and IQ1_M on both CPU and gfx1151. CPU served 16,389 engineering
  tokens +128 on 0.8B Q4_K_M/Q8_0, +32 on the other ten at 6 GiB host.
  Separate 0.8B mixed Q4_0 at 512 only on gfx1151.
  On gfx1151 all six tested 2B files served 4,095 + 2 and 8,191 + 2.
  Both sizes of Q4_K_M served 16,389 engineering-prose input tokens
  (+256 at 0.8B, +86 with natural stop at 2B). Q8_0 served the same
  prompt with 128 and 8 tokens respectively. Both Q2 mixes and IQ1_M
  at both sizes, and 2B Q1_0, served the same prose +32. Separately 0.8B Q8_0
  and 2B Q4_K_M generated 513 tokens on both CPU and ROCm. These are
  delivery checks, not full-state comparisons.
  Public CPU and ROCm use different arithmetic. None of these Q1 files followed
  the one-word instruction. All four CPU runs reproduced independent
  llama.cpp logits across that instruction and eight greedy decisions.
  On 0.8B IQ1_M the [backend difference](../serving-and-speculation/TODO.md#serving-and-speculation)
  reproduced between two CPU arithmetic profiles: gfx1151 matched CPU
  ReferenceV1 bitwise at all eight steps, not public CPU GGML. [Requantized low-bit checks](evidence/ROCM_AFFINE_K_2026-12-14.md#mixed-q2_k-and-q3_k)
  and individual dots cannot qualify other files or their quality.
  `part` for untested GGUFs credits shared codec work only, not model loading.

### Implementation order

- [x] [Packed prefill, tails and decode](#execution-foundations) and
  [ordinary GGUF through 4K](../serving-and-speculation/TODO.md#serving-and-speculation)
  on gfx1151 for 0.8B Q4_K_M and Q8_0. [Profile](../../../crates/zerogravity/src/builtins/text/gpu/load.rs)
  and [physical capacity](../../../crates/zerogravity-gpu/src/resident_program.rs)
  share the padding and reciprocal bound. No change to CUDA or Vulkan.
- [x] Extend the shared gfx1151 GGUF path to 8K, with full-state and
  HTTP checks on 0.8B Q1_0. Separately deliver 513 tokens on Q8_0.
  IQ1_M subsequently passed HTTP at 16K+, not a full-state comparison.
- [x] **0.8B Q1_0 beyond 16K on gfx1151.** HIP ordered rows through
  32,768. Whole-model [16,389+8 HTTP](../serving-and-speculation/TODO.md#serving-and-speculation)
  and separate 16,640-position physical check. A combined traversal hit
  the 160 s limit; split full CPU ReferenceV1 and HIP traversals matched
  over 248,320 logits and all 42 typed state domains (word digests),
  including restore/replay. Stale commit and one more token refused;
  physical charge zero, VRAM and KFD restored. Not 32K model evidence.
- [x] Bind the selected mixed-source gathers and projections, known
  residency strategies and public delivery. Both small sizes reached
  16K+ on all six GGUF files on CPU and HIP.
- [x] Extend [indexed CPU delivery](../serving-and-speculation/TODO.md#serving-and-speculation)
  through two full 27B mixed Torch prompt windows, terminal readout and
  one feedback against HF. Two live HTTP requests passed on all
  three sizes; queue pressure, cancellation and SDK stream resume on 0.8B
  and 2B. Both sizes shared resident BF16 FFN and readout projections
  across independent decode rows. All logits and domains matched isolation;
  both served mixed arrivals including 1,028+64. Windowed requests stay
  interleaved. At 27B mixed Torch CPU served 17+2 alone and 8+2 plus
  queued 5+2 through a stream disconnect and overload at 4 GiB. A
  16+1 survivor also finished alongside a 5+2 replacement after queued
  and active disconnects. Longer concurrent 27B histories remain open.
- [x] **27B ROCm Q4/Q8.** Verified rows and matching scale/bias planes
  into the original device leases. [ReferenceV1 checks](#execution-foundations)
  and [short cached HTTP](../serving-and-speculation/TODO.md#serving-and-speculation)
  passed. Both files also passed two active plus one pending, overload,
  disconnect and isolated replay on gfx1151. Q4 delivered 1,025+32;
  Q8 delivered identical 231+32 alone and under pressure. Q4 CPU
  served 211+2 and 37+8 at 4 GiB host. At 8,192 slots Q4 CPU handled two active
  and one queued. At 16,384 both cached CPU files admitted one, refused
  a peer and recovered. Longer independent coverage remains open.
- [x] [Qwen4 original source](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-original-safetensors):
  X2 managed publication and isolated reopening at 128 GiB. Reuse the
  [two low-bit snapshots](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-low-bit-snapshots).
- [x] [Qwen4 CPU MoE](#execution-foundations): original SafeTensors roles,
  sharded PLE, fused indexer, selected planes and all four split GGUFs.
- [x] [Qwen4 HIP matrices](#execution-foundations): dense, shared, routed
  and readout through complete private sessions on all five sources.
- [x] [Qwen4 HIP recurrence](#execution-foundations): transactional GDN
  banks and ordered grouped/tiled heads across the five private sources.
- [x] [Qwen4 HIP gathers and stream ops](#execution-foundations): token
  and PLE row decoding, residual mixers, expert activation, GDN and PLE
  convolutions with resident histories. All five private sources.
- [x] [Qwen4 HIP routing and attention](#execution-foundations): ranked
  expert reduction and shared gate, resident KV, mapped QK, softmax and PV.
- [x] [Qwen4 HIP rotary and sparse selection](#execution-foundations):
  resident pooled keys and transactional sums. Layer 3 Q8 through 2,060.
- [x] [Qwen4 HIP token addressing and coefficients](#execution-foundations):
  n-gram rows, GDN Log1p, stream scaling, scatter gates and PLE addition.
- [x] [Qwen4 HIP device-side expert chains](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-device-side-expert-chains-and-wide-attention):
  Q4 and original shared and routed SwiGLU matched separate operations;
  checked refusal and interrupted submission. All five sources matched
  short CPU state and logits. Mapped attention exact through
  32,768 KV rows. Pooled ranking discarded tied candidates and selected
  the final group at widths 4,097 and 8,192. These are physical operator
  tests, not a whole-model 32K result.
- [x] [Qwen4 HIP GDN output](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-device-side-expert-chains-and-wide-attention):
  normalized and gated heads share the recurrence submission. Original
  BF16 and Q4 matched logits and state; interrupted Q4 fenced siblings.
- [x] [Qwen4 indexed HIP restart](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-original-hip-continuation):
  original grouped value heads. HIP 16+3 matched uninterrupted CPU state,
  then rollback, full logits and state through 21. Not HF parity.
- [x] [Qwen4 Q4 full-trunk sparse HIP continuation](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q4-sparse-hip-continuation):
  tested both a CPU-seeded continuation and independent HIP computation
  from position zero in 22 bounded processes. All committed domains
  matched CPU Reference at 2,051. Alternate completion cancelled; same
  state. All logits and state exact through 2,053 with real feedback.
  Not a continuous HTTP prefill.
- [x] [Qwen4 Q8 whole-session CPU state](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-independent-sparse-sessions)
  across the sparse cutoff. Independent Haswell equality at six frontiers
  through 2,084, including restart with a partial group and both readouts.
- [x] [Qwen4 private scheduled HIP delivery](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-private-scheduled-hip-delivery)
  across all five sources. Two live roots, cancellation, retry, pressure,
  private HTTP and shutdown.
- [x] **Public routes, 30 Dec.** [X2 product checks](../serving-and-speculation/TODO.md#serving-and-speculation)
  for all three indexed CPU and ten paired Qwen4 CPU/ROCm combinations.
  Dynamic mixed Torch attention used 2,047 prior positions plus one new
  row in an analytic CPU test; captured steps retain the 64-position bound.
  Not an end-to-end 2K HF comparison.
- [x] **Implementation pass, 31 Dec.** All 40 selected pairs execute
  through product routes. Representative mixed-length, cancellation,
  refill and pressure checks passed alongside arithmetic, independent
  roots, rollback and physical completion. Scope and limits above apply.
- [~] Benchmark every length and concurrency against the specified
  upstream on matching weights. Investigate individual losses;
  no aggregate acceptance. Partial runs, unsupported formats, unavailable
  peers and unmeasured workloads remain open. [31 Dec X2 results](../../docs/CURRENT_BASELINE.md#same-file-gguf-serving-on-x2):
  C1 at 1K/2K + 64 on Q4_K_M, Q8_0, UD-IQ2_XXS, UD-Q2_K_XL, IQ1_M
  and Q1_0 at both small sizes, plus all C2–C8 widths at 1K + 64
  for 0.8B Q4_K_M. Initial CPU and HIP elapsed losses in both
  orders, including byte-identical Q8_0 continuations. See Q1 rerun above.

## Execution foundations

- [x] [Shared HIP matrix placement](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-shared-hip-weight-placement)
  on all five Qwen4 sources. X2 resident and partially placed sessions
  matched Reference. Cached 27B Q4 uses the same dedicated allocator and
  verified plane uploader: 24 vs 17+7 positions, 248,320 logits and 112
  domains, stale refusal and replay; interrupted transfer retained
  91,131,256 staging bytes and fenced as required. Packed dot checks
  passed on 24 encodings including an odd-byte MXFP4 expert view.
  Canonical ROCm GGUF uses observed capacity, not a 64 GiB software cap.
  The model envelope stays bounded by the request and live headroom.
  - A1: all 13 private-network `scripts/check.sh` phases passed, resuming
    `gpu`, `cpu`, `sdk`, `serving`, `native-protocol` and `native-ui` after
    local timeouts. Nine web tests and the production rebuild passed.

- [x] **One-bit CPU and 32-row HIP prefill, X2.** [Q1_0](../../../crates/zerogravity-cpu/src/source/quantization/avx2/small.rs)
  signs Q8 bytes with AVX-512 masks, including wrapping −128, for
  paired groups and 16 readers. Vector Q6_K folds adjacent integer groups
  before the original correction. Tiled IQ1_M/IQ1_S share IQ2 grid
  readers, folded eighths and per-half multipliers. All 248,320 logits
  exact vs Haswell twice on 257+2 for Q1_0, IQ1_M, both Q2 files at both
  small sizes, 0.8B Q4 and 2B Q8. [Serving results](../../docs/CURRENT_BASELINE.md#cpu-one-bit-and-vector-readout).
  - [gfx1151 packed prefill](../../../crates/zerogravity-gpu/src/resident_program/prefill.rs):
    32 rows in the same flight where arena plus peak scratch fit. A byte
    short falls back to a charged smaller tile. 32 vs 17+15, all logits
    and domains exact. At 1,024 capacity, 0.8B Q4 and IQ2: 909 launches,
    3,866,624 extra bytes. At 2,048, 2B Q8: 903, 4,521,984 B. 0.8B Q1
    through 16,640: 987 on the first 32-row tile, 50,126,848 B. Exact
    restore and replay. [Elapsed vs 16 rows](../../docs/CURRENT_BASELINE.md#hip-32-position-prefill).
  - Rechecked 24 formats at 32/16/3/2/1, ordered operators, cohorts,
    27B Q4 17+7 and 16+8, Qwen4 projected state, pressure, interrupted
    submission and unknown completion. 2B Q1 CPU and 0.8B Q4 HIP mixed
    wave, 429 and disconnect: all four replies matched isolation. All
    device leases retired; idle VRAM/KFD restored.
  - A1: all 13 private-network `scripts/check.sh` phases passed on the
    assembled CPU/HIP changes. Resumed at `cpu`, `sdk` and `native-protocol`
    after local timeouts. Physical results above are separate.

- [x] **Packed HIP producer checks and causal prompt tiles, X2.**
  [Fused Q8 preparation](../../../crates/zerogravity-gpu/src/quantization/activation_fused.rs)
  preserves the first signed extremum across lanes. With a spare binding,
  producers OR failures into the original sticky word and keep diagnostic
  planes. [Packed dots](../../../crates/zerogravity-gpu/src/hip/packed_rows.hip)
  share four consecutive Q8_0 blocks among four groups of four readers
  in a Wave32. Original reduction, no padded inputs. All 24 formats
  matched at 16/3/2/1 including the Q6 rounding witness. Opposite-signed
  maxima, nonfinite input and composite overflow exercised separately.
  - [Dense attention](../../../crates/zerogravity-gpu/src/resident_program/prefill/attention.rs):
    append, QK, softmax and PV once per eligible prompt tile. Immutable
    root, two private banks, exact visible and padded extent per row.
    Charge scratch growth or keep the serial span. No joined histories.
  - At 16 rows per tile, 32 tokens vs split/restore/replay: all 248,320
    logits and 42 domains exact. Dispatches 2,957 → 1,635 (0.8B Q4 at
    1,024), 2,897 → 1,611 (2B Q8 at 2,048), same arenas. 0.8B IQ2 at
    1,024 also passed with 1,635. Stale commit refused; leases released.
  - C4/C8/C2 unequal histories (0.8B Q4/2B IQ2/27B Q4) matched isolation
    through two decodes. Pressure, cancellation and unknown completion
    passed; interrupted Q8 fenced 1,733 handles with no publication.
    Mixed CPU 0.8B IQ2 and HIP Q4: four active, one queued, 429, live
    disconnect. All four replies matched isolated service, including
    1,028+64. Queue backing only (17,818 B). [Timings](../../docs/CURRENT_BASELINE.md#packed-hip-producers-and-causal-attention).
  - 27B Q4 16+8 at 4 GiB host: 8,185 → 5,153 launches, 112 domains.
    0.8B Q1_0 through 16,640 matched retained CPU ReferenceV1 including
    replay. Qwen4 Q4 projected session: CPU Reference matched at 5 and
    6, state through 14. Two admitted, third refused. VRAM/KFD restored.

- [x] **CPU two-bit prompt projections, X2.** [16-reader AVX-512 VNNI](../../../crates/zerogravity-cpu/src/source/quantization/avx2/paired_low.rs)
  for tiled IQ2_XXS and Q2_K. Correct signed products before integer
  reduction, keep the original Q2_K minima and FP32 order. 4,160/4,672 B
  per block within two existing Q6 slabs. Signed extremes and all 248,320
  logits matched on both small sizes of both files at 257+2 (128+128+1
  vs Haswell full batch); 0.8B Q4 and 2B Q8 rechecked. Q4 transactional
  parity, cancellation and atomic failure passed. [Elapsed gains](../../docs/CURRENT_BASELINE.md#cpu-two-bit-prompt-readers)
  vs prior ZG only, not against llama.cpp.

- [x] **CPU Q8_0 and ordered HIP prompt tiles, X2.** [CPU VNNI](../../../crates/zerogravity-cpu/src/source/quantization/avx2/small.rs)
  pairs 16 unscaled resident GGML vector readers. Subtract the input
  bias in i32, including four simultaneous (−128)² products. Eight FP32
  chains per input, 576 B within two 320 B slabs. Tails, scaled, windowed
  and Reference unchanged. Packed dots and Haswell logits matched exactly
  at 257+2 on both small Q8s and 0.8B Q4_K_M. Q4 both sizes: 513-row
  transactional parity, cancellation, retry and atomic failure passed.
  - [HIP schedule](../../../crates/zerogravity-gpu/src/resident_program/prefill.rs):
    common-root four-tap convolution writes both final banks, RoPE derives
    exact consecutive positions and private Q/K/V rows. Independent
    requests retain distinct positions. Widen vector finite checks. Real
    32-token tiles vs split/restore/replay: all 248,320 logits and 42
    domains exact. Forward dispatches 4,757 → 2,957 (0.8B Q4, capacity
    1,024), 4,697 → 2,897 (2B Q8, capacity 2,048). +31,744 B arena each.
  - Rechecked 0.8B Q1_0 through 16,640 vs retained ReferenceV1, 27B Q4
    16+8 at 4 GiB host (11,705 → 8,185 dispatches), stale refusal and
    replay. Qwen4 projected Q4 matched CPU Reference at 5 and 6, state
    through 14; two sessions admitted, third refused. VRAM/KFD restored.
  - Physical cancellation-sensitive products, intermediate overflow,
    both banks, stale/pressure and cancellation passed. Unequal histories
    at C4/C8 (0.8B Q4/2B IQ2) and C2 (27B Q4, 112 domains), two decodes
    exact. Unknown completion fenced 1,733 handles without publication.
    Mixed 0.8B CPU Q8 and HIP Q4: four active, one pending, 429, live
    disconnect, four replies exact vs isolated including 1,028+64. Only
    17,818 B of queue backing retained. [Timings and limits](../../docs/CURRENT_BASELINE.md#cpu-q8-and-hip-ordered-tiles).
  - Assembled with BF16 below: all 13 isolated check phases passed,
    resuming at CPU, SDK and native protocol after time limits. Completed
    phases: 3,395 Rust passes, 197 ignored.

- [x] **Indexed CPU BF16 reader and state reuse, X2.** Full 64-column
  blocks share one AVX-512F weight widening across four inputs. Retain
  all 64 independent FP32 chains, the Torch AVX2 tree and empty tail.
  The [GDN window](../../../crates/zerogravity-model-qwen35/src/reference/layer.rs)
  decodes parameters once and reuses each private bank after staging
  the intermediate state. Parallel heads, ordered positions, immutable
  predecessor and per-token publication. FP8 stays on its own operator.
  - Unrounded dot bits and strided padding matched independent dots,
    including a ninth reader. At both small sizes all 42 domains matched
    serial through 81 frontiers, all 248,320 final logits exact. Pressure,
    cancelled pair, retry and release to 16,001,819 B passed. At 27B,
    mixed Torch matched HF AVX2 on all 128 state components at 8, 16, 17
    and 18, plus logits at 17 and 18. Not a long-history HF comparison.
  - [Public C1](../../docs/CURRENT_BASELINE.md#original-bf16-cpu-serving-on-x2)
    at both small sizes, 1,033/2,063+64: faster in both orders than the
    prior build but slower than vLLM CPU. Fresh processes only. Repeated
    long-request failures excluded.

- [x] **CPU GGML prompt reuse, X2.** [Exclusive resident turns](../../../crates/zerogravity-model-qwen35/src/cpu_append.rs)
  use full projection tiles within the layer span (128 vs 32 on both
  small models). Shared workers, raw-only and windowed sources keep the
  shorter quantum. Preserve logical GGML batches, admission and a single
  cancellable publication. Narrow K projections balance ranges across
  available workers. AVX-512 VNNI pairs XOR stripes for 16-column affine K;
  AVX-512F shares dense prompt keys and values and keeps each width-128
  recurrent column live through both dots. Original reductions and AVX2
  fallback. Correct scalar GDN's empty-tail sign to match AVX2 and HIP.
  - X2 [real replay](../../../crates/zerogravity/tests/qwen_real_model.rs):
    Haswell complete logits exact at 257+2 on both Q4_K_M sizes and 0.8B
    Q8_0 (128 + 128 + 1), 19+8 on 0.8B IQ1_M and 65+2 on windowed 27B Q4
    (30 + 30 + 5). Both small Q4 files matched exclusive vs interleaved
    logits, feedback and state fingerprint across 513 inputs; cancellation
    at readout, retry and device errors preserved the predecessor.
  - Mixed 0.8B Q4 at four active plus one pending: overflow 429, stream
    cancellation, four replies exact vs isolated, only queue backing
    retained. The short 5+2 reply was ` the capital` on both builds,
    not ` Paris.`. Indexed CPU one/two-slot refusal, cancellation, peer,
    retry and release passed. Qwen4 IQ2 exact at 5+2 for CPU GGML vs
    Haswell and separately CPU Reference vs HIP. Signed underflow tested
    on scalar, selected SIMD and physical HIP. Assembled 0.8B Q4 CPU
    release delivered 16,389+128 over HTTP. All 13 isolated check phases
    passed (resumed at CPU, CPU product and native protocol after time
    limits; 3,394 Rust passes, 197 ignored across completed phases).
    [Timings](../../docs/CURRENT_BASELINE.md#cpu-ggml-prompt-reuse).

- [x] **Ordered HIP prompt recurrence, X2.** The [row schedule](../../../crates/zerogravity-gpu/src/resident_program/prefill.rs)
  batches regular strided views and GDN coefficients. A singleton ordered
  GDN span carries each column in registers across an even prompt tile.
  Start from the immutable root or the preceding tile’s private result;
  write both final banks. Independent decode roots never enter this path.
  Dense QK and AV check each output in the producer, retaining raw dots,
  future mask and exact source padding. No precision or commit change.
  - Real 32-position tiles, split prefill and replay: 0.8B Q4_K_M at
    1,024 capacity and 2B Q8_0 at 2,048 matched all 248,320 logits and
    42 domains. Dispatches 9,293 → 4,757 and 9,233 → 4,697 respectively,
    with 1,024 extra arena bytes. Replayed 0.8B Q1_0 through 16,640
    against the retained CPU ReferenceV1 result. 27B Q4 16+8, 112 domains,
    all logits and replay at 4 GiB host. Stale commits refused.
  - Dense score and value overflow, intermediate GDN readout overflow,
    Log1p, packed rows and independent width 2/4/8 cohorts passed. Qwen4
    projected Q4 matched state through 14, logits at 5 and 6. Healthy,
    pressure, cancellation and unknown completion checks passed, including
    quarantine of 1,733 handles with no publication. VRAM and KFD restored
    after process retirement. [Timings](../../docs/CURRENT_BASELINE.md#same-file-gguf-serving-on-x2).

- [x] **Indexed BF16 CPU prompt windows, X2.** [Torch projections](../../../crates/zerogravity-cpu/src/numerics/torch_cpu/projection.rs)
  use the existing output stripes across 3–32 readers. Retain the ordered
  dot and separate rounded resident / unrounded window finishes. [Indexed
  prefill](../../../crates/zerogravity-model-qwen35/src/reference/layer.rs)
  shares Q/K/V and output projections. Rotate each position independently,
  admit all live score planes and run each reader over its own visible
  KV extent. Preserve both BF16 casts, 32-lane PV and per-token publication.
  - 0.8B and 2B [release checks](../../../crates/zerogravity/src/builtins/text/tests/indexed.rs):
    81 frontiers each, all 42 domains and final 248,320 logits exact versus
    serial, including cancellation with private work outstanding. Pair
    refusal, cancel, retry, SDK and HTTP returned to 16,001,819 B. Both
    served [8,193+32](../serving-and-speculation/TODO.md#serving-and-speculation).
    Repeated 27B mixed Torch: HF AVX2 exact at 8, 16, 17 and 18, including
    all logits on the final two steps.
  - A1 strict CPU/model/SDK lint, CPU and model unit suites and all 13
    isolated `scripts/check.sh` phases passed. Resumed `cpu`, `cpu-product`
    and `native-protocol` after the deadline. Rust 3,392 passed, 0 failed,
    197 ignored. Existing GPU/`ash` warnings remain.
- [x] **Packed FP32 rounding and ragged rows, X2 gfx1151.**
  [Q8_0 regression](../../../crates/zerogravity-gpu/src/hip/packed_rows/tests.rs):
  `68 × (1025/1024)²` is a midpoint. Adding the prior `2⁻⁴⁸` through
  FP64 loses the deciding bit (`42884408`). Source FP32 FMA and HIP
  both give `42884409`. Use the same fused instruction after rounding
  the corrected Q6_K lane to FP32. No portable provider change.
  All 24 unscaled formats matched CPU at 16, 3, 2 and 1 rows (10,142
  words). Status, alias refusal and retirement passed. Non-power-of-two
  expert counts no longer need a second pack or padded inputs.
  Dense QK uses the wave dot through the last visible four-key group,
  then one thread per future column for `+0` dots and `−∞` scores.
  2B Q8_0 at 2,048 and 0.8B Q4_K_M at 1,024: tiled and split prefill,
  terminal decode and replay matched all 248,320 CPU Reference logits
  and 42 domains. Stale commit and overflow refused, physical charges
  zero and VRAM/KFD restored. [16K+ HTTP](../serving-and-speculation/TODO.md#serving-and-speculation)
  was separate.
- [x] **Independent packed HIP rows on X2.** The [resident tile](../../../crates/zerogravity-gpu/src/resident_program/prefill.rs)
  widens independent nodes, not stateful spans. Each root binds its own
  device token, position, KV and GDN. The original readout suffix runs
  per row; batched greedy produces private packets. Two or four columns
  share each decoded fragment. All 24 codec tests matched at 16/2/1 rows.
  - [Physical controls](../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification/gguf_cohort.rs):
    `ZEROGRAVITY_TEST_GGUF_COHORT=2` on cached 27B Q4 and Q8 at 4 GiB
    host, `4` on 0.8B Q4, `8` on 2B IQ2. Distinct frontiers, including
    an immutable fork at widths 4/8. Every teacher logit and all 112/42
    domains matched isolated HIP sessions. Two packet steps matched
    isolated selection, max bits and state, even with a changed host ID.
    496/186 shared projections, four sampler stages per decode. Stale
    and swapped packets rejected, PCI pressure refused before queueing,
    discarded Ready retried, zero retained physical and host charge.
  - `abort` on 0.8B Q8 interrupted a real two-row flight after sampler
    launch. Neither root advanced, 1,733 handles retained and device
    fenced. Process retirement restored 274,448,384 B VRAM and empty
    KFD, also checked after each normal run. No in-process recovery claim.
- [x] **Published Q1, independent CPU check on X2.** Majipa Q1_0 and
  IQ1_M at 0.8B and 2B. [Real replay tests](../../../crates/zerogravity/tests/qwen_real_model.rs)
  accept `ZG_LLAMA_PROMPT_IDS` (CSV) and `ZG_LLAMA_LOGITS` (consecutive
  little-endian full F32 vocabulary rows). Same-file llama.cpp 1.1.1,
  Haswell only, four threads, no BLAS, repacking, flash or GPU, F32 KV.
  One batched 19-ID `PARIS` prompt including special tokens, then each
  implementation fed back its own greedy IDs. All 32 × 248,320 words
  and selections identical. Both Q1_0s repeated line breaks; neither
  IQ1_M obeyed the request either. Not a GPU or internal-state comparison.
- [x] **Qwen4 scheduled HIP, X2 gfx1151.** All five [private workers](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-private-scheduled-hip-delivery)
  at 4 GiB host matched isolated peer output during cancellation and served
  5+2 over loopback. CPU IQ1_M and Q4_K_XL rechecked all 248,320 logits,
  cancelled publication, feedback and SDK delivery. A1 model tests and
  strict standalone CPU and HIP lint passed, including the HIP-only
  observation fixture. All 13 isolated workspace phases passed, resuming
  `cpu`, `sdk`, `native-protocol` and `native-ui` after bounded stops.
  No change to device arithmetic or public selection.
- [x] **Qwen4 HIP token addressing and coefficients, X2 gfx1151.**
  [All five sources](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-token-addressing-and-gdn-coefficients)
  matched short CPU logits and state at 4 GiB. Full-width addresses across
  EOS, 32,794 Log1p cases, legacy ordered rows, 12 masks in both modes, Q8
  layer 3 through 2,060 and five uncertain writes passed. Windowed 27B Q4
  3+24, all logits and 112 domains, stale refusal and replay passed. Physical
  use returned to baseline. A1 Qwen4 tests and strict HIP/model lint passed.
  All 13 isolated phases passed, resuming `gpu`, `cpu`, `sdk`, `serving`,
  `native-protocol` and `native-ui` after time limits.
- [x] **Qwen4 HIP rotary and sparse selection, X2 gfx1151.** [Q8 layer 3](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-rotary-and-sparse-selection)
  matched CPU across the first sparse query, tie, cancellation and rollback
  through 2,060 rows. All five sources at 4 GiB matched through 14 tokens;
  220,118,016 device bytes per session. Five interruption paths fenced
  publication. Ordered FP32, 12 supplied masks in both modes and 27B Q4
  3+24 replay with all logits and 112 domains passed. Resources returned
  at retirement. A1 Qwen4 tests and strict model and HIP lint passed.
  All 13 isolated gate phases passed, resuming `gpu`, `cpu`, `sdk`,
  `serving`, `native-protocol` and `native-ui` after time limits.
- [x] **Qwen4 HIP routing and attention, X2 gfx1151.** [All five](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-routing-and-attention)
  at 4 GiB host matched CPU through 14 tokens, including complete logits
  at 5 and 6. 219,447,296 device bytes per session. All four interruption
  paths fenced pending publication. Ordered FP32 and 12 supplied masks in
  both lane modes passed, not a sparse selector or whole-session claim.
  27B Q4 passed 3+24 with replay, all logits and 112 domains. All released
  their physical resources at retirement. A1 expert and Qwen4 tests and
  strict CPU/model/HIP lint passed after matching the batch row-count
  accessor to its GGUF feature guard. All 13 isolated gate phases passed,
  resuming at `gpu`, `cpu`, `sdk`, `serving`, `native-protocol` and
  `native-ui` after time limits.
- [x] **Qwen4 HIP gathers, streams and convolution, X2 gfx1151.**
  [All five projected sessions](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-gathers-streams-and-convolution)
  at 4 GiB host matched CPU logits and state at 5+1 and all committed
  state at 14. 198,475,776 device bytes per session. Partial admission,
  cancellation across PLE lane reuse, retry and three real uncertain
  dispatches passed. Ordered FP32 differential and windowed 27B Q4
  replay (3+24, all logits and 112 domains, restore and stale refusal)
  passed with resource release. Cache bridge, tensor windows, model tests
  and strict artifact/model/HIP lint passed on A1. All 13 isolated gate
  phases passed, resuming at `cpu`, `sdk`, `serving`, `native-protocol`
  and `native-ui` after the time limit.
- [x] **Qwen4 resident recurrence, X2 gfx1151.** [Real-source checks](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-resident-recurrence)
  passed for all five sources at 4 GiB host. 180 MiB of device matrices
  per session. Two live sessions, partial admission refusal, cancellation
  after enqueue and two-row rollback passed. All committed domains and
  248,320 logits matched CPU at 5+1. Interrupted matrix and GDN launches
  fenced publication and retained the provider and host charges.
  - The shared GDN signed-zero fix also passed 27B UD-Q4_K_M windowed
    replay (3+24, split 17+7). All 112 domains and 248,320 logits agreed;
    restore, stale refusal and release passed, 89.99 s, VRAM/KFD restored.
  - A1 Qwen4 tests and strict model and HIP Clippy passed. All 13 private
    `scripts/check.sh` phases passed, resuming `gpu`, `cpu`, `sdk`,
    `serving`, `native-protocol` and `native-ui` after bounded stops.
- [x] **Qwen4 hybrid ROCm, X2 gfx1151.** [Windowed HIP projections](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-windowed-hip-projections)
  at 4 GiB host, 512 MiB provider. All five families matched CPU logits
  and committed state at 5+1, including cancelled feedback and retry.
  Real post-launch interruption fenced both publication and further use.
  All 24 packed encodings passed at 1 and 16 inputs, including corrected
  Q6_K integer rounding. No device-state or public-route credit from
  these projection-only checks. A1 model tests, strict Clippy and all 13
  isolated gate phases passed, resuming `cpu`, `sdk`, `serving`,
  `native-protocol` and `native-ui` after bounded stops.
- [x] **Qwen4 CPU, X2.** [All five weight families](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#original-and-split-cpu-execution)
  ran private raw SDK generation under 4 GiB. Session pressure, cancelled
  commit, retry, split vs whole prefill, feedback and shutdown passed.
  All 248,320 logits agreed bitwise within each source. Original BF16
  uses FP32 source arithmetic; no Torch or cross-format parity claim.
  Focused cache, tensor-window, GDN and Qwen4 tests and strict Clippy passed.
  All 13 isolated A1 `scripts/check.sh` phases passed, resuming `gpu`,
  `cpu`, `cache`, `native-protocol` and `native-ui` after bounded stops.
- [x] **Windowed 27B GGUF, X2 gfx1151.** The [resident program](../../../crates/zerogravity-gpu/src/resident_program.rs)
  binds declared matrices against the same authenticated source used by
  CPU. Admit full device residency, not just the windows. [Transfer lifetime](../memory-and-streaming/TODO.md#memory-and-streaming)
  includes the real post-write quarantine control.
  - CPU ReferenceV1 Q4_0 now selects block versus lane reduction by the
    complete matrix height, not a window's row count. Single and packed
    cancellation-sensitive dots matched the unsplit controls (8 split
    3+3+2; 9 split 8+1). GGML vector arithmetic unchanged. This is a
    separate regression, not a claim that UD-Q4_K_M uses Q4_0.
  - [Release comparison](../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification.rs):
    4 GiB host, 40 GiB provider, 48 GiB device; 512 positions. Both
    snapshots refused a provider without room for roots before retry,
    then prepared all 497 projections. UD-Q4_K_M completed 3 + 32 prompt
    IDs (32 vs 17+15), decode, restore/replay, queue cancellation and stale
    refusal. All 248,320 logits and 112 state domains matched CPU
    ReferenceV1 bitwise. Host and device reservations released.
  - Q8_0 passed the same 3 + 32 prompt checks. Two bounded runs ended
    before decode/replay finished; neither is a full pass. With a full tile
    and tail (`ZEROGRAVITY_TEST_GGUF_SHORT=tail`, 3 + 24, split 17+7),
    the CPU reference fits one projection traversal for the 24 tokens.
    Full logits and state, decode, restore/replay, cancellation, stale
    refusal and reservation release passed in 141.01 s. KFD and VRAM
    returned to baseline after process retirement.
  - A1 strict HIP Clippy and focused route, layout and Q4_0 tests passed.
    All 13 isolated `scripts/check.sh` phases passed. Resumed `gpu`, `cpu`,
    `sdk`, `native-protocol` and `native-ui` after bounded interruptions.
- [x] **27B Q8_0, Linux CPU on X2.** [Managed Unsloth source](../memory-and-streaming/TODO.md#memory-and-streaming),
  original Qwen config, 4 GiB host. [Release replay](../../../crates/zerogravity/tests/qwen_real_model.rs)
  passed in 136.37 s. Pressure refused before advancement; retry selected
  ` Paris` (11751). Whole vs 4+1 prefill, decode, restore and replay
  agreed on all 248,320 logits and 112 domains. Foreign restore, pre-cancel
  and invalid ID refused; host ledger back to baseline. [Offline HTTP](../serving-and-speculation/TODO.md#serving-and-speculation)
  also passed. No independent parity, long-context or GPU claim.
  All 13 isolated A1 `scripts/check.sh` phases passed, resuming at
  `cache` and `native-protocol` after the bounded interruptions.
- [x] **27B UD-Q4_K_M, Linux CPU on X2.** [Sealed GGUF windows](../memory-and-streaming/TODO.md#memory-and-streaming)
  feed the existing dense forward. Reuse GGUF gathers, sibling packs and
  tiled dots with the logical prompt reduction. No full tensor borrow or
  resident-provider fallback. [Ordinary cached serving](../serving-and-speculation/TODO.md#serving-and-speculation)
  passed under a 4 GiB host limit.
  - [Release replay](../../../crates/zerogravity/tests/qwen_real_model.rs):
    live pressure refused without advancing, retry selected ` Paris` (11751).
    Whole vs 4+1 prompt, decode, restore and replay agreed on all 248,320
    logits and 112 domains. Foreign restore, pre-cancel and invalid ID
    refused. Host ledger returned to baseline. Internal agreement only;
    no upstream parity, extended context, Q8 or GPU claim.
  - All 13 A1 isolated `scripts/check.sh` phases passed, including single
    and split GGUF binding tests. CPU, SDK, native protocol and UI resumed
    after the 165 s limit. GPU checks were feature boundaries only.
- [x] **27B grouped GGUF ROCm, X2 gfx1151.** Same two originals as
  below. The recorded step repeats the compact 16-head Q/K bank across
  48 values. State, coefficients and output follow the value heads.
  [HIP](../../../crates/zerogravity-gpu/src/hip/f32_gdn.hip) indexes the
  compact bank directly. Flat multi-request CUDA batches reject this layout.
  - Original Q2_K and IQ2_XXS [gathers](../../../crates/zerogravity-gpu/src/embedding.rs)
    passed direct provider comparisons including signed zero and subnormal
    scales. IQ2_XXS uses the admitted shared codec grid, not expanded rows.
  - [Release comparison](../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification.rs)
    on each file: 497 projection bindings, 3 + 32 prompt tokens (32 vs
    17+15), decode and restore/replay. All 248,320 logits and 112 state
    domains bitwise equal to CPU ReferenceV1. Queue cancellation and stale
    commit refusal passed. Host reservations returned to baseline, device
    reservations to zero. Short mode (`ZEROGRAVITY_TEST_GGUF_SHORT=1`):
    36 positions used at 512 capacity, not the 259-position padding check.
  - Separate physical probes: sibling roots, cold pressure and completed
    abandonment passed. Unknown completion after a cached launch kept the
    root, fenced the device and retained source, service and 24 handles
    until process retirement. [HTTP results](../serving-and-speculation/TODO.md#serving-and-speculation).
  - All 13 isolated A1 `scripts/check.sh` phases passed. Resumed CPU,
    SDK, native protocol and UI after the 165 s process limit.
- [x] **27B grouped GGUF CPU, X2.** Managed data-only bundle
  `unsloth/Qwen3.8-27B-GGUF@4af51b3542f775b0a8e4b310bfb3f17e01c306c9`,
  UD-IQ1_M and UD-IQ2_XXS with original Qwen3.8 sidecars, no conversion.
  The [dense forward](../../../crates/zerogravity-model-qwen35/src/forward.rs)
  shares the normalized 16-head Q/K tile across 48 value heads, with
  separate convolution and state extents.
  - Whole vs split replay first agreed even with wrong text. Independent
    controls caught unscaled readout using the lookup table instead of
    `output.weight`. Both files have a separate Q3_K head. Corrected
    [CLI and HTTP](../serving-and-speculation/TODO.md#serving-and-speculation)
    agreed with same-file greedy llama.cpp on the tested prompts.
  - [Release replay](../../../crates/zerogravity/tests/qwen_real_model.rs)
    on each file: 9 vs 8+1, decode and restore/replay, all 248,320 logits
    and 112 domains equal (158,072,832 B prompt state). Pre-cancel and
    invalid ID preserved the root; foreign restore refused. [Host pressure
    and release](../memory-and-streaming/TODO.md#memory-and-streaming) passed.
    No long-context, multi-request, quality or performance acceptance.
  - All 13 isolated A1 `scripts/check.sh` phases passed, resuming
    interrupted phases under the 165 s limit. The sparse-file test now
    distinguishes the unadmitted size limit from scoped host exhaustion.

- [x] **Mixed Torch CPU prompt windows, X2.** Up to eight consecutive
  IDs per [transaction](../../../crates/zerogravity-model-qwen35/src/source/binding/window/cpu.rs).
  [Share each authenticated projection](../../../crates/zerogravity-model-qwen35/src/forward/window_rows.rs),
  not the dot reduction. Preserve singleton convolution, recurrence and
  KV order; read out the last position only. Bound transport by the scan
  chunk and encoded row, not just the 8 MiB target. No recorder change.
  - A1: eight positions plus a three-ID tail, cancelled after readout,
    retried and decoded one more. Every state domain and logits identical
    to serial execution. Host charges retired. Also checked a 520-byte
    projection spanning more than 32 authenticated 16-byte chunks.
  - X2 27B, 4 GiB host: independent eager HF AVX2 trajectory below
    extended to `11 → 220 → 16 → 24 → 24 → 23`. Input `11,220,16,24`
    published once. All 248,320 logits, selected maximum and 128 state
    components matched at that frontier and after consuming the selected
    24. No comparison of intermediate prompt readouts in this run.
    Host back to baseline, KFD empty and VRAM 274,448,384 B.
  - **Two full prompt windows.** Extended the same natural HF setup to
    18 positions in three bounded processes. At six and 12 restored the
    HF cache with native update calls; rechecked every component, readout
    digest and feedback ID before continuing. Rust at 4 GiB used one
    continuous session: 8 + 8 state-only, one terminal row, one feedback.
    All 128 components matched at 8, 16, 17 and 18, including head-major
    KV. All 248,320 BF16 logits and selected maximum matched at 17 and 18
    (next IDs 15 and 11). HF supplied earlier inputs; no intermediate
    Rust readout. Host back to baseline, KFD empty, VRAM 274,448,384 B.

- [x] **27B BF16 feedback and independent Torch CPU checks, X2.**
  The [private worker](../../../crates/zerogravity/src/builtins/text/original_cpu.rs)
  distinguishes reference decoding with Torch projections (`IndexedBf16`)
  from mixed Torch arithmetic throughout (`TorchBf16`). The latter always
  uses verified windows, SiLU GDN, gated attention and four convolution
  frames. The checks below used singleton turns. Captured steps remain
  limited to 64. The [shared session](../../../crates/zerogravity-model-qwen35/src/source/binding/window/cpu.rs)
  publishes only after successful readout and cancellation checks.
  - **Negative control:** both profiles selected 220 then 16 from 11.
    Reference vs Torch differed on 198,165 then 209,185 logits and 108
    then 109 of 112 domains. Conv0 agreed; recurrence already differed at
    layer 0. Do not transfer parity or change reference state identities.
  - [Independent check](../../../crates/zerogravity/src/builtins/text/tests/indexed/numerical.rs):
    `accepted-original-full-window-1.json`, first HF cohort. Inputs 11 and
    **forced** 353 selected 220 and 2688. At both commits, exact digests of
    all 248,320 BF16 logits and 112 domains (128 components): Conv4,
    key-major FP32 recurrence and K/V reordered to head-major. Late cancel
    after cached logits left the binding unchanged; retry matched.
  - **Natural greedy feedback, 30 Dec.** Fresh HF text forward, 851 raw
    source parameters across 18 shards, Transformers 5.17.0 eager, PyTorch
    2.13.0+cpu, four threads. Constrain ATen, oneDNN and MKL to AVX2.
    `11 → 220 → 16 → 24`: Rust at 4 GiB matched all 248,320 BF16 logits,
    selected maxima and 128 state components at **each** step. Late cancel
    at the second readout left the binding unchanged; replay and host
    retirement passed. Rechecked the pinned teacher independently.
    With only ATen constrained, the upstream CPU build differed from the
    teacher in two first-layer Conv4 values and 256 recurrent values at
    input 11. Constraining oneDNN/MKL or disabling MKLDNN removed that
    first-layer difference. No tolerance change, claim about unrestricted
    kernels, all intermediates or long contexts.
  - Strict lint and all 13 isolated A1 `scripts/check.sh` phases passed;
    resumed `cpu`, `cpu-product` and `native-protocol` under the 165 s cap.

- [x] **Windowed indexed CPU BF16, X2.** The [same worker](../../../crates/zerogravity/src/builtins/text/original_cpu.rs)
  selects verified row windows when total weight bytes exceed configured
  host capacity, not after an admission failure. One descriptor lease,
  verified index and all 18 original `Qwen/Qwen3.8-27B` shards. Only
  compact parameters are copied; matrix tiles span the full input width.
  The [shared CPU dot](../../../crates/zerogravity-cpu/src/numerics/torch_cpu/projection.rs)
  preserves pair and tail order, raw accumulations and BF16 boundaries.
  - The recurrent payload alone is 144 MiB. Indexed BF16 AVX2 retains
    the layer, context and per-domain limits instead of the old 128 MiB
    aggregate cap. Charge live roots, drafts, staging and workspace to
    the source host. FP8 and other numerical policies unchanged.
  - [Private SDK](../serving-and-speculation/TODO.md#serving-and-speculation):
    5 + 1 under 4 GiB, pressure refusal without publication and full
    release. Initial load rejected the extended approved tokenizer under
    a Base-only check. Validate the actual vocabulary and both stop IDs
    for indexed sources; FP8 still requires Base.
  - A1 synthetic hybrid: streamed four-position prefill matched owned
    serial domains at every commit, then decode domains and logits exactly.
    Foreign-root refusal and full release passed. Distinct three-row
    activations over two output tiles matched unrounded single-token
    calls. Not independent full-model 27B parity.
  - All 13 isolated A1 `scripts/check.sh` phases passed. Resumed `cpu`,
    `sdk`, `native-protocol`, `native-ui` and `portable-release` after
    the 165 s process limit.

- [x] **Published Q1 and merged GGUF projections, X2 CPU and gfx1151.**
  `Majipa/Qwen3.5-{0.8B,2B}-GGUF` Q1_0 and IQ1_M, verified managed
  data bundles `one08-mj` and `one2b-mj`, original read-only sidecars.
  Q1_0 uses a tied Q6_K table; IQ1_M uses Q5_K with additional Q4_K,
  IQ2_XXS and Q2_K matrices. No conversion or draft execution.
  - 2B first refused missing `blk.0.attn_qkv.weight`. The [model](../../../crates/zerogravity-model-qwen35/src/lib.rs)
    checks each pair independently, rejecting overlaps and wrong extents.
    The [same forward](../../../crates/zerogravity-model-qwen35/src/forward.rs)
    projects the original `attn_qkv_gate` and `ssm_beta_alpha` matrices
    and splits typed activation views. 0.8B uses separate matrices.
  - [Physical state](../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification.rs):
    all 248,320 logits and 42 state domains bitwise equal to CPU
    ReferenceV1 on both 2B files and 0.8B IQ1_M at 260/512, 0.8B
    Q1_0 at 8,192/8,192. Tiled and split prompt, queued cancellation,
    stale refusal, restore/replay and zero final reservation; the 8,193rd
    token failed without changing the binding. [Public completions](../serving-and-speculation/TODO.md#serving-and-speculation)
    are not independent upstream parity or quality evidence.
  - [Ordered softmax](../../../crates/zerogravity-gpu/src/hip/ordered_f32.hip):
    stage wide rows in the result buffer, preserving eight-lane sums and
    ordered binary64 accumulation. Exact masked rows across 4,096/4,097
    and 8,191/8,192, including poisoned future and equal scores. Healthy
    pressure and unknown completion passed; unknown retained 24 handles
    and fenced 64 MiB until exit. KFD drained; VRAM back to 274,448,384 B.
  - All 13 isolated A1 `scripts/check.sh` phases passed. Fixed a missing
    exhaustive match in the BF16 plan fixture, then resumed `cpu`,
    `cpu-product`, `native-protocol` and `portable-release` at the 165 s cap.

- [x] **Published mixed GGUF, X2 CPU and gfx1151.** Unsloth Qwen3.5
  0.8B and 2B UD-IQ2_XXS (95 IQ2_XXS projections, tied Q5_K) and
  UD-Q2_K_XL (52 and 50 Q2_K projections respectively, tied Q6_K), plus
  2B Q4_K_M. Verified HF bundles `low08-ud` and `low2b-ud` in X2's
  managed cache, original sidecars bound read-only. No requantization.
  - [Shared gather](../../../crates/zerogravity-gpu/src/embedding.rs):
    single and batched tokens reuse the affine projection bit planes.
    Q4_K and Q5_K physical provider first/last rows matched the scalar
    codec bitwise on miss and hit, including signed zero and subnormal
    scales. No published Q4_K **embedding** claim.
  - [Full-model checks](../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification.rs):
    all five files matched CPU ReferenceV1 through tiled and split prompt,
    PV padding transition, decode at 260/512 and replay (248,320 logits,
    42 domains). Queued cancellation, stale refusal, zero final reservations.
    Binding checks retain coordinate, overlap and malformed-input coverage
    without the old host timing loop. Healthy pressure and unknown completion
    passed separately; unknown retained 24 handles and fenced 64 MiB until
    exit. KFD drained and VRAM returned to 274,448,384 B.
  - [Ordinary serving](../serving-and-speculation/TODO.md#serving-and-speculation)
    is a separate short check. Not general quality, longer context or
    independent upstream parity.
  - A1 cold tied-source refusal passed. All 13 isolated `scripts/check.sh`
    phases passed, resuming `gpu`, `cpu-product` and `native-ui` after
    the 165 s cap.

- [x] **Indexed BF16 CPU execution, X2.** The [held snapshot](../../../crates/zerogravity-artifacts/src/cache/leases.rs)
  supplies the authenticated index and original shards under one host
  admission. The model checks BF16 matrices while preserving FP32 GDN
  coefficients. [Causal windows](../../../crates/zerogravity-model-qwen35/src/reference/state/prompt.rs)
  share FFN and GDN projections across eight or four rows. Keep the
  per-row BF16 attention reduction and the original coordinator. Stage
  KV suffixes and intermediate GDN domains, not extra roots. Charge the
  full backing capacity, falling back to exact extent when optional
  64-position rounding would exceed the state bound.
  - On approved 0.8B and 2B, all 42 domains matched serial BF16 at
    each of 81 frontiers, including cancellation with staged rows and
    retry across the first KV page. All 248,320 final logits identical.
    [Private delivery](../serving-and-speculation/TODO.md#serving-and-speculation)
    passed separately. Not independent full-logit parity or public access.
  - The FP8 Base path retains its separate math, single-file binding
    and sole end-of-text stop. No new Surogate execution on A1 or X2.
  - All 13 isolated A1 `scripts/check.sh` phases passed, resuming
    `cpu`, `cpu-product`, `native-protocol` and `acquisition` after
    the 165 s process limit.

- [x] **Packed HIP projections and real GGUF state, X2 gfx1151.**
  [24 unscaled formats](../cpu-gpu-optimization/TODO.md#cross-backend-optimization-reuse),
  16/8/4/2 positions on the same admitted arena, scalar odd tail and
  decode. No request padding or change to ReferenceV1. The existing
  [physical test](../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification.rs)
  now fills the wide KV planes instead of only allocating them.
  Unsloth 0.8B Q4_K_M and Q8_0: 4,095 inputs, final-slot decode,
  4,097th token refused without publication. All 248,320 logits and
  42 state domains exact vs CPU ReferenceV1 at 4,096 and after restore
  and replay. Unsloth 2B Q8_0: same parity at 260 in a 512-slot session,
  with short public delivery checked later. All three: tiled vs split readout, queued
  cancellation, stale refusal and zero final reservation. Healthy
  pressure and unknown completion controls passed; unknown retained
  24 handles and a fenced 64 MiB until process exit. KFD cleared and
  VRAM returned to 274,448,384 B. No new performance measurement.
  All 13 isolated `scripts/check.sh` phases passed, resuming at `cpu`,
  `cpu-product` and `native-ui` under the 165 s process cap.

- [x] **Wider original BF16 prefill, X2.** Admit 256-row native HIP V2
  plans for the same geometries as 128. Reuse the existing singleton
  cold selection at context ≥ 8,192, admitted workspace, ordered 64-row
  recurrence and reference-order projections. No new kernel, cohort or
  page layout. Original 27B, contiguous, context 9,216: R128 and R256
  matched all 112 state domains, full logits and greedy ID/max at 1,024,
  2,042, 2,063 and 8,197 plus the next decode each. Withheld terminal
  prefill and decode at 2,042 preserved binding and state; retry exact.
  Both owners retired; KFD cleared and VRAM returned to 274,448,384 B.
  All 13 isolated workspace phases passed across capped runs, resuming
  at `cpu`, `cpu-product`, `native-protocol` and `portable-release`.
  Direct execution only. Ordinary wider-route delivery and performance
  are not established by the [earlier R128 runs](../../docs/CURRENT_BASELINE.md#four-model-comparison-scope).
- [x] [Dynamic FP8 CPU host admission](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#host-admission--16-dec).
  The original arbiter covers each proposal alongside live roots and
  charges scratch separately. Surogate pressure, cancellation, losing
  drafts, rewind, exact retry and final slice release passed. The
  former 4,639-position payload ceiling was not a host fit result.
  The new private limits (9,216 positions, 256 MiB) still require
  admission against the same live ledger.
- [x] [Scaled GGUF CPU model plans](evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#direct-qwen35-cpu-plan-and-execution).
  Preserve the authenticated weight/scale pair in recording, prefill and
  decode. Derived Q8_0 prefill/decode matched Haswell; scheduler split,
  unchanged root on refusal and rewind/replay matched all Rust state domains.
  Unqualified roles, product routing and providers remain closed.
- [x] [Genuine AXERA 2B NVFP4 GGUF](evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#axera-qwen35-2b-nvfp4).
  X2 direct CPU: all 187 pairs, including the separate head, bound once.
  All logits and 42 domains matched Haswell at sampled frontiers through
  8K. All 128 greedy decisions and vocabularies matched. Split, refusal
  and replay passed; no product or GPU admission.
- [x] [Private AXERA CPU serving](evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#private-axera-cpu-serving).
  X2, 4 GiB: pinned raw completions, cold and session refusal, active
  cancellation, retry, SDK/HTTP natural stop and ledger release passed.
  SDK text, counts and stops matched Haswell at 1K/2K/8K/16K, not
  default Zen 4 at 1K–8K. Bounded Q8_0 quality comparison only.
- [x] Private AXERA batch `229bb65c`: all 13 isolated A1 workspace
  phases passed across capped runs, resuming at `cpu-product`.
- [x] [Published GGUF F8_E4M3](evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#published-gguf-f8_e4m3).
  A1 CPU: all 312 dense matrices, sampled embedding rows and all 768
  patch channels matched Haswell. Not a runnable Granite or Qwen model.
- [ ] Resume the F8 A1 workspace gate from `cpu` through `tooling`.
  `source` and `gpu` passed. The 165 s cap interrupted `cpu` in `mcp_http`.
- [ ] Qualify scaled F8 model execution, device admission and completion
  separately. Investigate the managed pull's by-name cache length warning.
- [x] [Private FP8 prefill and decode](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#state-only-prefill-and-decode--16-dec).
  Admitted 2,052 state-only advances, terminal readout and decode through
  source EOS on the 2,053-ID Standard prompt. All 232 delivered vocabularies
  and 42 state domains at each sampled frontier matched the ordered Rust
  all-readout control. Refusal, unchanged root, retry and release passed.
- [x] [Independent FP8 Standard parity](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#independent-standard-replay--16-dec).
  Rust state-only prefill and ordered PyTorch matched all 232 vocabularies
  through source EOS, and all 42 domains at five frontiers. Rust admission
  released state and source charges.
- [x] [Longer/concurrent FP8 host fit](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-prompt-and-concurrent-host-fit--16-dec).
  The 4,231-ID request stopped at EOS after 193 decisions while the
  Standard root stayed live. Overlapping terminal drafts, pressure refusal,
  cancellation, exact retry, over-extent refusal and charge release passed.
- [x] [Bounded FP8 quality comparison](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#bf16-quality-comparison--17-dec).
  Compared to the cached official BF16 control on 512 aligned prose targets:
  perplexity +1.06%, mean KL 0.012709, and 473/512 top choices equal. This is
  one excerpt, not a model-quality or product acceptance gate.
- [x] [Independent FP8 4K parity](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#independent-4k-replay--17-dec).
  The same 4,231-ID request matched ordered PyTorch through all 193 greedy
  decisions and all 42 domains at five frontiers. Rust released state and
  source charges. Separate from the concurrent fit check.
- [x] [Shared ordered CPU attention](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-cpu-attention--20-dec).
  Borrow Qwen KV and stream BF16 value panels for Qwen and Gemma.
  One Surogate layer at 2,053 IDs: 29.15 → 9.62 s mean with exact
  outputs and KV. One layer reached 7,116 before the time guard.
  Short model replays and synthetic 8K PyTorch operator comparisons
  matched. No whole-model speed claim.
- [x] [Independent FP8 8K parity](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#segmented-8k-replay--22-dec).
  Rust and ordered PyTorch matched all 26,321,920 logits, 106 greedy
  decisions and all 42 domains at ten frontiers on 8,188 prompt IDs.
  Terminal pressure refusal, cancellation, exact retry and release passed.
- [x] [Overlapping FP8 8K drafts](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#overlapping-8k-drafts--22-dec).
  Under 2 GiB, 7,824 + 8,064 fit; 8,064 + 8,064 refused. After publication
  and last-reader release, retry matched every logit and state domain.
- [x] [Additional BF16 comparison](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#additional-bf16-samples--22-dec).
  On 384 targets across technical prose, Rust and license text, FP8
  perplexity rose 1.37%. Top choices agreed on 372. Not general quality.
- [x] [Private FP8 SDK completion](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-sdk-completion--22-dec).
  Raw and externally rendered Base inputs matched ordered PyTorch.
  Model-config EOS, hidden delimiter accounting, streamed and terminal
  bytes, pressure, active cancellation, retry and shutdown passed.
  Test-only adapter; implicit chat refused.
- [x] [Private FP8 SDK workloads](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-sdk-workloads--23-dec).
  1,005 prompt IDs and 12 outputs. Two shorter requests matched
  ordered PyTorch and isolated SDK runs. Peer cancellation preserved
  the survivor; shutdown restored the 4 GiB ledger to baseline.
- [x] [Private FP8 host pressure](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#sdk-host-pressure--23-dec).
  Load and submission failures rolled back. With a live peer, the
  worker rejected the first readout after 18 commits. Survivor and
  retry matched isolated streams under unchanged pressure. Shutdown
  restored the host baseline on four and eight cores.
- [x] [Private FP8 SDK cold fit](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#cold-sdk-fit--23-dec).
  At 2 GiB, four cores served two 122-ID inputs and, separately, one
  1,005-ID input. Before the Split fix, eight cores failed tokenizer
  admission even with four Rayon threads. At 2,112 MiB the pair
  passed on eight cores. All paths restored the baseline.
- [x] [FP8 Base raw continuations](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#raw-continuations--23-dec).
  Two of eight greedy continuations matched BF16 throughout. Neither
  model reproduced a full source suffix. Both repeated text. The SDK
  matched input IDs, usage and decode and released its charges.
- [x] [Context and repetition](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-raw-context--23-dec).
  With 192 instead of 64 preceding IDs, all eight initial matches to
  the source were unchanged. Both models still repeated headings and
  fields. Lower repetition sometimes hid copying from the input.
- [x] [Grounded Base completions](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#paired-record-retrieval--23-dec).
  FP8 and BF16 each passed all eight changed-answer pairs, distractor
  controls and name reversals. Only the first quoted field was scored.
- [x] [Mixed-length FP8 SDK fit](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#mixed-length-sdk-requests--23-dec).
  Under 2 GiB on four cores, the short request finished during 1K
  prefill. Both streams matched isolated controls. Cancelling prefill
  preserved the short result. Both runs restored the host baseline.
- [x] [FP8 CPU product eligibility assessment](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#cpu-product-eligibility--23-dec).
  Offline run and serve refused the managed SafeTensors layout before
  opening weights. A GGUF peer was not published. The private SDK
  passed the same raw prompt. No product eligibility granted.
- [x] [Reusable FP8 CPU session](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#model-owned-session--23-dec).
  Qwen owns prompt ingestion, greedy readout and committed feedback.
  Cancelled decode retried exactly. The private worker preserved both
  mixed-length streams, peer isolation and host release. Offline run
  and serve still refused the source.
- [x] [FP8 CPU source preparation](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#verified-cpu-preparation--23-dec).
  Exact manifest, paths and roles, admitted weight and tokenizer
  lifetimes, Base stop and raw-only completion verified. Refusal and
  release passed. Public selection unchanged.
- [x] [Private FP8 CPU worker startup](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-worker-startup--23-dec).
  Caller limits, cancellation, unpublished failure, same-runtime
  retry and host release checked. Public selection unchanged.
- [x] [Private FP8 CPU serving](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-loopback-completions--23-dec).
  Short JSON and streamed completions matched both SDK controls.
  Chat refusal, disconnect, listener shutdown, surviving HTTP and
  SDK requests and final host release passed. No public route.
- [x] [Private FP8 HTTP under load](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-http-under-load--23-dec).
  The 1,005-ID stream matched the SDK control at 2 GiB. A 122-ID
  peer survived both an in-stream error and a pre-stream HTTP 503.
  Retry and release passed without raising the host limit.
- [x] [Private FP8 CPU capabilities](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-cpu-capabilities--23-dec).
  SDK and HTTP agreed on the loaded source, CPU placement and limits.
  Chat, Responses, conversation token counting and realtime refused
  before scheduling. Raw JSON and streaming controls passed.
- [x] [Eight-core FP8 CPU fit](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#eight-core-sdk-fit--23-dec).
  The approved Split program needs two live save deltas, not two per
  branch. Startup, two overlapping 122-ID requests, cancellation and
  host release passed at 2 GiB. Constructor rollback passed at 1,920 MiB.
- [x] [Large output reservations](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#large-output-reservations--23-dec).
  Verified ByteLevel width and observation-aware transport saved
  101,169,970 reserved bytes at cap 7,680. After pressure release,
  JSON and SSE passed on four and eight cores at 2 GiB. Both stopped
  at three tokens. Detailed observations remain limited to 512.
- [x] [Sustained FP8 HTTP output](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#sustained-http-output--23-dec).
  At 2 GiB, ordinary JSON and SSE matched an observed 128-token SDK
  completion. A short peer finished during decode. A 576-token stream
  survived a peer disconnect and matched isolated JSON on all 2,336
  bytes, usage and finish reason. Host release passed.
- [x] [Private FP8 retrieval under load](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#retrieval-under-load--23-dec).
  With 11 distractors, FP8 and BF16 retrieved both Cedar codes.
  At 2 GiB, both interleaved FP8 streams matched their isolated
  64-token results, including usage and finish. Host release passed.
- [x] [Private FP8 mixed queue](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#mixed-sdk-queue--23-dec).
  At 2 GiB, decode and prefill advanced with two requests waiting.
  Overflow returned 429. Both queued requests and a retry finished
  during prefill. All five results matched controls. Host release passed.
- [x] [Longer FP8 SDK histories](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-sdk-histories--23-dec).
  At 2 GiB on four cores both 448-ID inputs matched isolated 64-token
  results. Nine visible CPUs: one draft refused after 291 commits;
  peer exact. Both shutdowns restored reservations. Eight CPUs:
  both decoded, full delivery unverified at the time cap.
- [x] [Split cache and wider FP8 fit](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#split-reverse-cache-and-wider-sdk-fit--23-dec).
  Keep initialized reverse DFAs but not unused growth. The 448-ID pair
  matched isolated controls at 2 GiB with nine and 16 visible CPUs.
  Full-mask startup, private HTTP, cancellation and shutdown passed.
  Eight cores: short pair and cancellation now fit at 1,920 MiB.
  Constructor rollback passed at 1,536 MiB on both masks.
- [x] [Base output width and full-mask HTTP](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#base-output-width-and-full-mask-http--23-dec).
  The authenticated Base decoder emits at most 128 bytes per ID.
  At 2 GiB, the 7,680-cap retry passed on four, eight and 16 visible
  CPUs. Both refusal paths, peer preservation, JSON/SSE usage and
  release passed. Three tokens generated before stop. Separately,
  full-mask 576-token SSE survived peer disconnect and matched JSON.
- [x] [Full-mask mixed prefill](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#full-mask-mixed-prefill--23-dec).
  At 2 GiB on 16 logical CPUs, the 122-ID request finished during
  1,005-ID prefill. Both matched isolation. Direct cancellation and
  HTTP disconnect preserved the peer. The queued request progressed
  before the peer finished. Host release passed in all three cases.
- [x] [32-row FP8 retrieval](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#32-row-retrieval-under-load--23-dec).
  FP8 and BF16 retrieved all three Cedar codes across the code change
  and name swap. Both FP8 pairs matched isolation at 2 GiB on 16 logical
  CPUs. Shutdown restored the host budget.
- [x] [FP8 CPU capacity at 2K](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#split-stack-and-2k-capacity--23-dec).
  The verified Split stack reserves 58,251,264 fewer bytes. At 2 GiB
  the 1,984-ID prompt progressed under two full K/V reservations.
  Peer readout, cancellation, refusal, retry and release passed.
- [x] [FP8 CPU delivery at 2K](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-cpu-prefill--24-dec).
  Shared ordered GDN and FP8 widening: 1,005 + 12 in 58.00 s vs
  140.93 s. At 2 GiB the private worker delivered 1,984 + 64 in
  131.74 s. Usage, length stop, cancellation, retry and release passed.
  Two interleaved 996-ID retrieval requests answered correctly and
  matched all 64 tokens each in isolation.
- [x] [Shared Split and FP8 context](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#anchored-split-and-longer-sdk-context--24-dec).
  At 1.5 GiB, 2,496 + 64 completed on all 16 logical CPUs. At 2 GiB,
  8,128-ID prefill progressed under pressure with an exact peer,
  cancellation, retry and release. Full 8K delivery remains open.
- [x] [Shared CPU worker](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-cpu-worker-and-long-prompt--25-dec).
  Borrow GDN history and share the projection pool across the token.
  [Interleaved projections](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#independent-projection-blocks--25-dec)
  and [shared register reductions](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-register-reductions--25-dec)
  preserved the full 2K stream (82.09 s, 2 GiB).
  [Conv4 and FP8 row reuse](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#fp8-row-reuse-and-four-tap-convolution--25-dec):
  keep the four-row tile dormant; the selected compact layout with
  native convolution FMA replayed 2K exactly in 87.59 s. No delivery
  gain. [Staged interleaved KV](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#staged-interleaved-kv--25-dec)
  replayed 2K exactly in 75.57 s. Keep grouped W8A8 FMA dormant.
  [Paired GQA and streamed KV](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#paired-gqa-and-streamed-kv--25-dec)
  matched 2K in 74.07 and 73.38 s; the 1K control was slower.
  Full 4K still hit 165 s with whole-prefix staging.
- [x] [Private FP8 4K delivery](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#immutable-host-kv-append--25-dec).
  Append immutable KV tails under full draft reservations. All 42
  domains matched full-copy replay across growth and snapshot restore.
  At 2 GiB, 4,032 + 64 in 160.84 s; all three append builds matched
  all IDs, text, length stop and 4,095 commits.
- [x] [Shared FP8 prompt projections](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-fp8-prompt-projections--25-dec).
  One slot, four intermediate prompt rows per weight read, one commit
  per turn. Each root matched serial replay across growth. Pressure
  fallback and queued cancellation passed. 1,005 + 12 in 27.93 s;
  1,984 + 64 in 51.82 s and 4,032 + 64 in 103.86 s, exact.
- [x] [Shared prompt attention](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-prompt-attention--25-dec).
  Share KV reads from the first complete prompt window, with distinct
  softmax lengths and PV tails. Exact 1,005 + 12 in 26.33 s,
  1,984 + 64 in 51.12 s and 4,032 + 64 in 99.30 s at 2 GiB.
- [x] [Register-tiled PV and native softmax](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#register-tiled-pv-and-native-softmax--25-dec).
  Exact 1K/2K/4K in 24.23/47.28/93.75 s at 2 GiB. Keep the
  tested two-output W8A8 kernel dormant; one output cost less.
- [x] [Packed prompt rows and native gates](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#packed-prompt-rows-and-native-gates--26-dec).
  Eight state-only rows with smaller fallbacks; exact 1K/2K/4K
  in 19.82/39.52/75.03 s at 2 GiB. Still one root per turn.
- [x] [Private FP8 8K delivery](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-qkv-and-eight-position-attention--26-dec).
  Shared QKV and eight causal steps: 8,128 + 64 in 155.45 s at
  2 GiB, length stop, 8,191 commits and release. Profiled run timed
  out. Exact 2K/4K controls in 36.57/71.67 s.
- [x] [Concurrent private FP8 2K delivery](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#concurrent-2k-delivery--26-dec).
  At 2 GiB both 1,984 + 64 requests matched isolation in 140.28 s.
  Both histories live after feedback, 4,094 commits and full release.
- [x] **Indexed BF16 CPU replay on 2B.** Reused the [original-source
  control](../../../crates/zerogravity-model-qwen35/tests/support/qwen_bf16.rs)
  with the approved 2B snapshot and a 6 GiB ledger. All eight greedy
  IDs on “The capital of France is” matched independent Transformers
  eager PyTorch 2.14 CPU, one token per call. Internal paired and
  state-only prefill, full/compact verification, pressure, rollback
  and final release passed. The proxy needed exact scoring for 13,355
  of 1,986,560 rows and retained 289,044,480 bytes. Trained K=1 accepted
  three proposals, delivered eight exact target packets and matched
  all 43 ordered state domains. No suffix hit. Not independent logit
  or MTP parity, long-context performance or a public route.
- [x] [4K repetition check](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#raw-4k-repetition--26-dec).
  The free BF16 continuation differed from FP8 immediately. Given the
  FP8 history, BF16 agreed on all 53 decisions after the first 11.
  Neither free run missed a stop.
- [ ] **FP8 beyond private execution.** Broader quality and concurrent fit,
  product eligibility and device execution remain open. Keep Base
  tokenization, ordered W8A8 and BF16 exceptions. No automatic conversion,
  weight-only fallback or public route.
- [x] [GGUF final FFN crop](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-final-ffn-crop--18-dec).
  Compute the last-layer FFN only for the requested output row. Real 0.8B
  and 2B replay matched; Q4_K_M prefill was neutral near 1K and 0.9–1.8%
  faster near 2K. Same-file llama.cpp remains faster.
- [x] [Shared CPU recurrence fusion](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-recurrent-state-passes--18-dec).
  Fuse state updates with their original dots. Q4_K_M full-logit and
  state replay exact at 2K; 5–7% lower at ~1K, mixed at ~2K. The quieter
  2K profile confirmed less recurrent work; K projections still dominate.
- [x] [CPU eight-column K contraction](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-eight-column-k-prefill--18-dec).
  Exact at 2K; 12.1% fewer user instructions but flat cycles and mixed
  wall time. The original selector was rejected. Q6_K retains the
  reusable eight-column primitive without a production selector.
- [x] [CPU affine K slab metadata](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-affine-k-slab-metadata--18-dec).
  Select the eight-column Q4_K/Q5_K epilogue with contiguous Q8_K
  scales and sums. L5 prefill took 8–9% less time near 1K and 4–14%
  less near 2K. Four-column Q6_K and tails unchanged. Larger tiling and
  the remaining same-file Haswell gap are performance follow-ups.
- [x] [CPU paired affine K bands](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-paired-affine-k-bands--19-dec).
  Share Q4_K/Q5_K weight-block decode between eight-column bands. Exact
  logits and state through first decode, 5.2–5.3% fewer user instructions,
  mixed 1K/2K timings on L5. Retain without selecting it in production.
- [x] [CPU cache-blocked affine K](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-cache-blocked-affine-k--19-dec).
  Q4_K/Q5_K slab reuse and token-lane interleaving retained without a
  selector. Exact logits and state; 6–7% fewer user instructions, no
  repeatable Standard wall-time or cycle gain.
- [x] [CPU causal prefill spans](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-causal-prefill-spans--19-dec).
  Admit up to 128 rows per layer, parallelize independent GDN heads and
  causal queries, retain 32-row projection tiles. L5 0.8B Q4_K_M mean
  prefill time fell 30.3% / 40.5% at 1,024 / 2,053 IDs. Exact logits,
  state, active cancellation and retry passed.
- [x] [CPU striped affine K and causal convolution](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-striped-affine-k-and-causal-convolution--20-dec).
  Stripe Q8_K activations across four tokens per AVX2 vector; process
  independent four-frame windows and GDN gates in parallel. Mean
  1,024 / 2,053-ID prefill fell 19.5% / 8.3% vs `1fbb42d3`. Exact
  terminal and first-decode logits, state and cancellation replay.
- [x] [CPU sibling KV reuse](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-sibling-kv-reuse--20-dec).
  Share keys across two heads and values across up to four. Exact replay
  and cancellation. 1.6% fewer user cycles; 2K mean −0.7%, 1K median
  unchanged and mean +2.2%. Kept adjacent-query PV for longer trials.
- [x] [CPU paired stripes and parallel rows](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-paired-stripes-and-parallel-rows--20-dec).
  Pair Q8_K tokens, specialize 128-wide GDN and parallelize independent
  row operations. Mean 1,024 / 2,053-ID prefill fell 6.6% / 3.9% vs
  `6ce30a7b`. Exact logits, state, active cancellation and retry.
- [x] [CPU attention panels and Q6_K stripes](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-panels-and-q6_k-stripes--20-dec).
  Block dense value attention by reduction lane, vectorize validation
  and share Q6_K blocks across eight tokens. Mean 1,024 / 2,053-ID
  prefill fell 7.5% / 6.0% vs `856eabb5`. Exact logits, state,
  cancellation and retry. Pairing alone gave mixed results at 2K.
- [x] [CPU sixteen-token affine K](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-sixteen-token-affine-k--20-dec).
  Direct Q4_K/Q5_K shares block decode across two bands. Block output
  stores, vectorize Q8_K packing and validate completed GDN state per
  head. Mean 1,024 / 2,053-ID prefill fell 7.4% / 10.2% vs `139f9aca`.
  Exact logits, state, cancellation and retry.
- [x] [CPU final attention crop](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-final-attention-crop--20-dec).
  Keep every K/V append, compute only the requested final query, share
  rotary phases across heads. Exact logits, state, cancellation and retry.
  Retain striped K panels without selecting them.
- [x] [CPU extended prefill](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-extended-prefill--20-dec).
  Share key blocks across causal queries, widen grouped PV and unroll
  both affine K bands. Mean time vs `0d29d0d0`: −0.1% / −1.4% / −23.0%
  at 1,024 / 2,053 / 8,192 IDs in both orders on four cores.
- [x] [Shared optimization contracts and device follow-ups](../cpu-gpu-optimization/TODO.md#cross-backend-optimization-reuse).
  Group direct CPU projections over identical input rows; reuse the windowed
  pack logic. Qwen3.5 and Qwen4 share the prompt reduction boundary.
  [Cross-backend list](../cpu-gpu-optimization/BACKEND_PARITY.md#reusable-optimizations-by-backend)
  separates implemented paths from transfers still requiring qualification.
  [New model bindings](../../../docs/KERNELS.md#adding-a-model) reuse the
  same causal output rule across Qwen and Gemma4 text, and common CPU
  weight stripes across GGUF, BERT and Gemma4 audio. Original matrices
  share authenticated window traversal. Direct and windowed GGUF queries
  reuse compatible suffixes of full input packs, not cropped state.
  Specialize by arithmetic and state effects, not model identity.
- [x] [L5 Q4_K_M prefill parity at 8K](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-causal-value-panels--20-dec).
  Share dense GGML value panels across query pairs, split KV groups and
  reuse score storage. Mean 32.90 s vs 34.71 s Haswell-only at 8,192 IDs.
  Faster in both orders at 1K/2K/8K. Exact logits, state, cancellation
  and retry. Same CPU operator for all eligible GGUF weight encodings.
- [x] [Shared small-block projections](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-small-block-stripes--20-dec).
  Stripe eight direct Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 inputs. On L5, 0.8B
  Q8_0 used 34.4% / 34.4% / 18.5% less time at 1K / 2K / 8K.
  Exact terminal and first-decode logits, all 42 domains, cancellation
  and retry. Terminal logits matched Haswell-only. Against Haswell,
  1K mixed and 2K won both orders.
- [x] [Q8_0 four-output × two-input comparison](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q8_0-tiles-and-activation-packing--20-dec).
  The GGML tile matched both vectors and both states but used more
  instructions and lost at 8K. Retain the primitive without selecting it.
  Vectorize packing on the existing stripes. Lower pack cost in both
  Standard profiles. Split 8K vs Haswell; no latency parity claim.
- [x] [Q8_0 extended prefill diagnosis](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-direct-causal-scores--20-dec).
  Direct head-major QK removes a full score plane. At 6,144 keys,
  16 readers fit instead of eight. Less scratch and copying, but no
  latency win over the previous Rust path. Qwen4 shares retained KV
  validation for dense and sparse queries; no new real-weight run.
- [x] [Shared CPU worker balance](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-worker-balance--20-dec).
  Overlap independent direct projection tiles within the pack budget.
  Keep each GDN head on the full ordered span. Q8_0 won both 1K orders
  vs Haswell-only, split 2K and lost both 8K. QK + grouped PV account
  for ~74–84% of cycles above linear growth. No sustained worker skew
  large enough to explain the gap; runnable delay varied sharply.
- [x] [Shared CPU attention locality](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-locality--20-dec).
  Pair normalization with PV and stage reused key heads in aligned
  blocks. At 2K Q8_0 took 3.5% less time than Haswell-only. Split
  1K and 8K. Q4_K_M 8K lost 1.1% wall time vs prior Rust despite
  lower CPU time. Preserve causal tails and the 4 MiB score budget.
- [x] [Dense CPU reader sizing](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#dense-cpu-reader-sizing--20-dec).
  Balance pairs within the existing 4 MiB. Keep causal order and the
  projection cap. Up to 14 readers at 8K, six at 16K. Long Q8_0
  prefill took 2.8% less time vs prior Rust, faster in both orders.
  Against Haswell-only, 8K and Long split. No consistent lead.
- [x] [Dense CPU KV groups](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#dense-cpu-kv-groups--20-dec).
  Stage 36.5% / 46.5% fewer keys at 8K / 16K with the same 4 MiB.
  Q8_0 beat Haswell-only through 8K in both orders. Long split under
  contention; no consistent wall-time gain over prior Rust. Q4_K_M
  used 1.1–1.2% fewer user cycles at 8K, mean wall time flat.
- [x] [CPU value panels and scaling](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-value-panels-and-scaling--20-dec).
  Share a 64-token panel across four readers in two channel strips.
  Q8_0 split 8K vs Haswell-only and lost Long by 11.4% and 2.0%.
  Both lengths split vs prior Rust under varying load. Exact logits
  and state; no established Long speedup.
- [x] [CPU attention worker waves](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-worker-waves--21-dec).
  Fill worker waves within the existing passes and reuse scores across
  KV groups. Four readers beat pairs at 8K / 16K; leave token-axis V
  packing unselected. Q8_0 prefill beat Haswell-only in both orders
  at 1K, 8K and Long. Split 2K and above-linear growth under varying load.
- [x] [CPU attention score rows](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-score-rows--21-dec).
  Reuse rows across batches. At 16K, QK setup fell from 13.93 to
  3.39 ms per 128-query layer. The trailing pair finished last in
  only 5/192 passes. Do not split it. Reuse won all 16 isolated
  16K pairs but lost both 4K and 8K means. Long Q8_0 lost both
  orders to prior Rust and Haswell-only under unequal load.
- [x] [CPU value channel waves](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-value-channel-waves--21-dec).
  At one group per worker, keep each full quartet on one worker.
  Use two channel strips otherwise. At 16K, value time fell
  77.54 → 61.07 ms in the isolated repeat. Q8_0 Long beat
  Haswell-only by 15.7% / 8.8%. Long split vs prior Rust
  (+1.0% / −2.9% time); user cycles fell in both orders.
- [x] [Q4_K_M prefill and feedback](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q4_k_m-prefill-and-feedback--21-dec).
  On four cores, 0.8B Q4_K_M beat Haswell-only llama.cpp in
  all eight direct prefill comparisons. Long took 83.708 / 76.505 s
  vs 97.785 / 97.598 s. Above-linear growth split. Decode was
  slower at every length. At 8K, 64 calls averaged 94.5 / 81.1 ms
  vs 27.5 / 27.3 ms. All logits matched; Rust recovery was exact.
- [x] [CPU single-reader attention](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-single-reader-attention--21-dec).
  Stripe QK, share value loads across four siblings and enter the
  pool once per GGML token draft. On L5 Q4_K_M, Long decode fell
  from 168–191 to 59–74 ms per call. Haswell-only llama.cpp stayed
  ahead at every length. Full logits, Rust state and recovery matched.
- [x] [CPU decode head scheduling](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-decode-head-scheduling--21-dec).
  Split private GDN matrices inside the native GGML worker scope.
  At 2K, four adjacent pairs averaged 27.55 → 26.16 ms per call.
  1K split with a higher p95. Keep 128-channel value strips.
- [x] [CPU Q8_K correction reuse](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q8_k-correction-reuse--21-dec).
  Reuse signed sums across output rows in the existing x86-64 pack.
  Won three of four adjacent 1K and 2K decode pairs per length.
  Host delay varied. Keep paired QK dots; both alternatives lost at 8K.
- [x] [CPU private recurrent proposals](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-private-recurrent-proposals--21-dec).
  On shared banks, initialize the private proposal with decay across
  value heads. Keep unique banks in place. At 2K, three of four
  adjacent pairs improved (27.70 → 26.60 ms mean). 1K and 8K
  split. Long decode lost both orders (+1.59 / +2.95 ms).
- [x] [CPU Q6_K scale reuse](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q6_k-scale-reuse--21-dec).
  Share the widened correction scales with the AVX2 products. Four
  adjacent 1K decode wins, 2K split. Retired instructions fell 2.1%
  across both prompts including prefill. Long prefill improved in
  both orders, with or without 64 decode calls. Host load varied.
- [x] [CPU streaming packed readout](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-streaming-packed-readout--21-dec).
  At 2K, full dots took 5.99 ms median vs 5.85 ms for the 208.6 MB
  scan and 2.51 ms with hot rows. Coarser minima lost. Two-row T1
  lookahead and worker-local checks improved 228/256 paired heads
  across 1K–Long. Full-token results mixed.
- [x] [CPU packed affine K scales](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-packed-affine-k-scales--21-dec).
  Byte shuffles cut 1K+2K user instructions 2.0% including prefill.
  With KV lookahead, 8K / Long decode CPU fell 5.0% / 10.1%.
  Wall time barely changed at Long and rose 5.1% at 2K.
- [x] [Shared CPU Q8_K projections](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-shared-q8_k-projections--21-dec).
  Direct and windowed AVX2 batches share block decoding across
  four inputs for all 15 formats. Both 1K and 2K prefill improved
  in both orders on three derived mixes. Full logits and retry exact.
- [x] [Shared CPU small-block projections](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-shared-small-block-projections--21-dec).
  Four-input Q1_0, Q2_0, IQ4_NL, MXFP4 and scaled NVFP4. Fixed
  dense IQ4_NL vs vector/routed rounding. Q1_0, Q2_0 and MXFP4
  beat Haswell for prefill + 64 steps at 1K/2K in both orders.
- [ ] **Isolate CPU decode losses.** Q1_0 lost 3–4% against
  `6b66930f`; Q2_0 split. The quieter 2K control repeat still
  lost 2.7% on Q4_K_M. IQ4_XS split; delay varied.
- [x] [CPU streaming paired QK](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-streaming-paired-qk--21-dec).
  At 8K and Long ~93% of first QK time was in worker stripes.
  Finish sibling pairs per key and share adjacent KV heads when
  stripes suffice. QK won 125/128 paired tokens at 8K and Long.
  Dots and scores stayed exact. Keep separate score storage.
- [x] [CPU paired PV lane updates](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-paired-pv-lane-updates--21-dec).
  Value reads and lane updates dominate; reduction took <0.05 ms
  per token at 8K / Long. Two updates per accumulator visit cut
  mean paired PV time 9.8% / 4.8%. Only Long won both orders.
  In a quieter repeat, full decode still cost 0.15–0.24 ms more
  at 1K–8K. Track these small losses separately from contention.
- [x] [CPU whole-head softmax](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-whole-head-softmax--21-dec).
  Direct writes across whole heads cut paired wall time 30% / 41%
  at 8K / Long with higher CPU. All five intermediate arrays
  matched across 1,536 layer inputs. Keep small regions serial.
  Long decode won both orders; 8K split and the adjacent repeat
  lost 0.64 ms per step. Recheck 8K CPU and p95 with the next change.
- [x] [CPU recurrent validation](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-recurrent-validation--21-dec).
  Parallel prior checks cut scan + update time in 50/62 rotations.
  Parallel draft checks won all 256 pairs but more than doubled
  first-pass CPU. Combined decode lost six of eight orders;
  draft-only lost three of four. Keep both primitives available,
  both scans serial in Qwen3.5. Revisit at comparable runnable
  delay if the worker schedule changes.
- [x] [CPU sibling GEMV](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-sibling-gemv--21-dec).
  One immutable input across consecutive compatible matrices.
  GDN, Q/K/V and FFN gate/up need 66 instead of 138 preparations.
  At 8K first-execution estimates fell 9.03 → 8.75 ms with pack
  sharing and to 8.38 ms with concurrent siblings. Full-token
  means improved at 1K and 2K, split at 8K and rose at Long.
  Runnable delay varied in the same direction.
- [x] [CPU packed sibling rows](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-packed-sibling-rows--22-dec).
  For narrow Q4_K/Q5_K/Q6_K rows use 128 KiB ranges, local
  finite checks and T1 four rows ahead. First-visit elapsed
  and process CPU time fell in all 32 matched rotations across
  1K–Long. At 8K: 7.475 → 7.268 ms per token. Whole-token
  means and CPU improved at 1K–8K in both orders.
- [x] [Recheck Long and isolate wider K rows](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-mid-width-k-rows--22-dec).
  Narrow streaming won sibling time on 105/128 matched Long
  drafts. Draft means split, paired medians improved in both
  rotations. The slow block did not repeat. No consistent
  downstream loss; the three earlier release losses still stand.
  Two-row T1 in 128 KiB ranges won on 226/320 paired GDN and
  attention output groups. Keep FFN down on the prior schedule.
  With just the selected change, projections won 133/192 pairs
  at 1K–8K. Full decode split there; 8K used more CPU in both
  orders. Long improved in both with less runnable delay.
- [x] [CPU exclusive KV append](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-exclusive-kv-append--22-dec).
  At Long KV handle copies averaged 3.87 ms and root replacement
  and release 3.38 ms in the instrumented baseline. Count uniform
  rows without scanning. Transfer the lists only for exclusive
  appends. In one alternating Long run, setup + publication fell
  6.48 → 1.06 ms. Full calls won all 32 adjacent pairs. Separate
  release decode orders split at every length.
- [x] [CPU serial finite checks](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-serial-finite-checks--22-dec).
  On identical prefill chunks KV reuse won 86/128 at 8K and
  21/32 Long replays. At 2K total time rose 5–14 ms. Keep one
  append path. The shared finite scan uses an exponent mask
  or AVX2 unsigned max for ≥4 KiB. Max won 447/448 paired
  draft scans. All validation boundaries stay in place.
  Prefill won 7/8 vs `0bf48290`, decode means 5/8 with higher
  CPU in six. The separate 2K/8K prefill losses of `0bf48290`
  vs the old clone path remain unexplained.
- [x] [CPU private GDN columns](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-private-gdn-columns--22-dec).
  At width 128 with AVX2/FMA, combine rounded decay and K dot on
  a local column and write only the final proposal. On live inputs
  this won 509/512 paired proposal timings across two rotations.
  Decode means won 2/8 vs `5bbae14a`, 4/6 on adjacent raw
  comparisons. New adjacent runs split at each raw length.
  Both Long wins had much less runnable delay. No consistent
  whole-token gain or isolated prefill regression.
- [x] [CPU attention validation](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-validation--22-dec).
  Share the exact QK and softmax scaled-pair check. At ≥1,024
  elements use guarded AVX2 comparisons and a separate unsigned
  max for PV. On live inputs at 1K–16K the checks won 255/256,
  246/256 and 252/256 paired per-token scan totals respectively.
  At Long, first-visit means together fell 513 → 342 µs/token.
  Decode won 3/8 vs `831032b2`.
  Recheck vs `831032b2`: 8K decode and Long prefill were faster
  in both orders, 8K prefill and Long decode slower in both.
- [x] [CPU convolution proposals](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-convolution-proposals--22-dec).
  A shared prior cost 96–117 µs/token to copy. Build the raw
  row and shifted triples together with safe Rust `unzip`.
  It won 382/384 paired live timings across two rotations.
  First visits saved 19–47 µs/token. Preserve the in-place
  step on unique histories and the distinct widened F16 sum.
  Mean decode beat `351af3ce` only in 2/8 runs, both with less
  runnable delay. CPU time per decode rose in 7/8.
  Adjacent recheck: all three raw lengths split. At 8K with
  similar delay, means differed by 0.06 ms. Long was faster
  in the one order checked.
- [x] [CPU grouped RMS](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-grouped-rms--22-dec).
  For four heads on AVX2, transpose rounded FP32 squares
  and keep one ordered sum per FP64 lane. First visits fell
  from 167–170 to 76–83 µs/token across GDN and attention.
  The transpose won 234/234 complete paired totals.
  Against `686d32f8`, raw decode wall and CPU means lost
  all three forward comparisons and won all three in reverse.
  Long prefill and decode lost twice with more runnable delay
  and CPU time. See the matched recheck below.
- [x] [Long recheck and direct CPU SiLU](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-silu-and-long-recheck--22-dec).
  Long RMS lost both separate runs again. At comparable delay
  interleaved prefill slices averaged 0.8% faster and decode
  0.6% slower. No isolated large regression. Direct SiLU saved
  37–58 µs/token on first visits vs clone and in-place. It won
  183/183 paired totals across convolution, output gate and FFN.
  Against `a33849ff`, mean decode won 4/8; only 8K improved
  in both orders. All eight prefill and combined times beat
  Haswell-only llama.cpp; all eight decode means trailed it.
  All 13 isolated workspace phases passed across the initial
  run and unchanged-source resumes on `c82610c8`. No device run.
- [x] [CPU decode gap](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-decode-gap--22-dec).
  At 1K–2K, serial prior scans and draft validation cost
  1.52–1.57 ms/token. Pool entry and return took ~0.04 ms.
  The paired QK deficit grows with context. 8K decode split:
  Haswell used more CPU forward, Rust saw more delay in reverse.
  At Long, QK trailed by 2.32–2.66 ms
  in the quieter runs. Prefetching eight keys ahead instead
  of four saved 0.16 ms on first visits. No production change.
- [x] [CPU QK lookahead](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-qk-lookahead--22-dec).
  Prefetch eight keys ahead for one reader. Compared with four,
  decode improved in both orders at 8K and Long but slowed
  in both at 1K and 2K. On low-delay interleaved calls the
  median savings were 0.021 ms at 8K and 0.236 ms at Long.
  Direct stores showed no consistent gain. Contiguous rows
  won every layout replay, excluding copy cost.
  All 13 isolated `scripts/check.sh` phases passed across
  the initial run and unchanged-source resumes on `b3e26dab`.
- [x] [CPU QK final-line hint](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-qk-final-line-hint--22-dec).
  Keep the last-word T0 hint. Tested against `b3e26dab`
  and Haswell in both orders.
  First QK visits improved at all four lengths. Quiet median
  forward time improved at 8K and Long, not 1K and 2K.
  Long's quiet mean rose 0.080 ms. Only 2/8 release decode means
  beat prior Rust. Less runnable delay coincided with each win.
  All 13 isolated `scripts/check.sh` phases passed on `7b161eb1`,
  including a warm `cpu` retry after the 165 s cap. GPU feature
  boundaries only; no device run.
- [x] [CPU immutable key pages](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-immutable-key-pages--22-dec).
  Prefill-only groups of ≤32 keys won every balanced first-visit
  block. Quiet median savings at 8K / Long: 1.207 / 2.327 ms.
  Including construction, Long won both release orders vs
  `7b161eb1`, 8K split. Exact feedback and cancellation/retry.
  Diagnostic only: 32 B instead of 16 B per K and V handle,
  1,148 vs 96 KiB of Long K payload pinned by a sparse selection.
- [ ] **Parked:** compact key-only pages for retained CPU QK.
  Group at real prefill boundaries only. Keep raw and late
  provider inputs, V storage, sparse budgets, exact prefix
  identity and checkpoint order. Charge retained allocations,
  scratch and snapshots. No committed-tail copy on append.
  Verify transactions, rollback and both release orders before
  selecting the path. Finish the assembled gate on changed code.
- [x] **L5 Q4_K_M speed parity at 1K/2K.** At `0d29d0d0`, direct prefill
  beat Haswell-only llama.cpp in 8/10 orders per prompt, including all
  four quieter repeats.
  Mean time −0.2% / −5.3% at 1,024 / 2,053 IDs. Shared-host variance
  leaves 1K at parity. No serving or decode speed claim.
- [x] [CPU paired value attention](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-paired-value-attention--19-dec).
  Reuse each value load across sibling heads without changing FMA order.
  On real 0.8B Q4_K_M prompts, prefill took 14% less time at 2K and 22%
  less at 8K; final and first-decode logits and state fingerprints matched.
- [x] [Immutable CPU KV validation](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#immutable-cpu-kv-validation--19-dec).
  Validate retained rows at admission; keep raw-row and external output
  checks. Q4_K_M prefill took 16% less time at 2K and 41% less at 8K on L5;
  terminal/first-decode logits and all 42 post-decode state domains matched.
- [x] [8K CPU GGUF and cancellation](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#8k-cpu-gguf-and-cancellation--16-dec).
  Unsloth 0.8B Q4_K_M and Q8_0 matched Haswell on an 8,188-ID prompt
  through all 391 decisions. Host prefill fences cancelled slices before
  publication; retry, stale refusal and exact state replay passed.
- [x] [Original 2B Q4_0 at 8K](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#original-2b-q4_0-at-8k--16-dec).
  Matched modern Haswell through EOG on the same 8,188 IDs: 118 decisions,
  29,301,760 exact logits. Cancellation, stale refusal and replay passed.
- [x] [Unsloth 2B Q8_0 at Standard](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#unsloth-2b-q8_0-at-standard--17-dec).
  X2 CPU matched Haswell through all 157 decisions on the 2,053-ID prompt.
  Terminal cancellation/retry and first decode replay matched all 42 Rust
  domains. No route change.
- [x] [Unsloth 2B Q8_0 at 8K and 16K](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#unsloth-2b-q8_0-at-8k-and-16k).
  X2 CPU: 69 decisions through stop and 256 to cap, respectively.
  All 80,704,000 logits matched Haswell. Cancellation, stale refusal,
  rewind and retry passed across all 42 Rust domains.
- [x] [Pinned bulk comparison](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#pinned-bulk-control-on-the-recovered-8k-corpus--16-dec).
  Restored `d812350` and the separate 8,192-ID October corpus. Both original
  models matched the top token, not the terminal logit bits. The 2B maximum
  shared top-20 logprob gap was 0.632. Original failing IDs remain missing.
- [x] **Pinned bulk localization.** On the first 64 IDs, repacking changes
  layer-0 QKV before recurrence. Disabling BLAS restores the sampled 2B
  output projection; disabling repack restores both QKV vectors. Pinned
  Softplus still differs. Modern Haswell matched sampled stages and full
  terminal logits on both models. No arithmetic change.
- [x] [Fresh 8K GDN comparison](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#fresh-8k-gdn-comparison).
  Both originals matched Haswell bitwise on full logits and all 42
  domains at six frontiers through 8,192 + 1. This supersedes recovery
  of the [lost stream](../numerics-and-context/TODO.md#accepted-investigation-findings--6d74f76),
  not the historical findings.
- [x] [Bounded GGUF quality comparison](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#bf16-quality-comparison--17-dec).
  Same 512 prose targets and official BF16 control as FP8. Q4_K_M: perplexity
  +5.25%, 443/512 top choices equal. Q8_0: +0.16%, 497/512. No general quality
  or speed claim.
- [x] [16K CPU Q4_K_M](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#16k-cpu-q4_k_m--18-dec).
  Cached Unsloth 0.8B: 16,389 input IDs, 110 decisions and 27,315,200
  logits exact to Haswell-only through EOG. Rust cancellation and replay
  matched all 42 domains.
- [x] [Cold CPU fit and Long CLI generation](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cold-cpu-fit).
  The existing CLI completed the same 16,389-ID request at the 128-output cap
  with 109 emitted tokens. Forced headroom still refused. Full logit and state
  checks belong to the direct CPU comparison above.
- [x] [16K CPU Q8_0](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#16k-cpu-q8_0--18-dec).
  Cached Unsloth 0.8B, same 16,389 IDs: all 164 decisions and full logits
  matched Haswell-only through EOG. Cancellation and replay passed for
  all 42 Rust domains. [Ordinary CPU CLI](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#q8_0-long-cli--22-dec)
  returned 128 tokens at the output cap on the same prompt. No GPU check.
- [x] [Original 2B Q4_0 at 16K](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#original-2b-q4_0-at-16k--19-dec).
  Same 16,389-ID prompt: 102 exact Haswell decisions through EOG.
  Cancellation, stale refusal and exact replay passed for all 42 Rust
  domains. The ordinary CLI at 18,432 slots emitted 101 tokens under
  the 128-output cap and shut down cleanly. No GPU check.
- [ ] **Broader GGUF coverage.** Extend source, quality and context
  coverage. Keep AR1 and bulk schedules distinct. Preserve the
  [bounded 4K ROCm scope](#execution-foundations); qualify more sources,
  independent quality, longer contexts and CUDA separately.
- [x] [Qwen4 Q8 sparse CPU prefill and retry](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-sparse-prefill-and-retry).
  On X2, 2,083 journal IDs and eight decisions matched Haswell through
  frontier 2,090. Prepared-tail cancellation, feedback retry and release
  passed. No internal state-byte equivalence claim.
- [x] [Qwen4 Q8 sparse state replay](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-sparse-state-replay).
  On X2, captured layer inputs reproduced Haswell GDN, PLE, KV and
  indexer state across the cutoff. All 330 sparse masks matched.
  Operator comparison, not independently generated session state.
- [x] [Qwen4 state-only CPU prefill](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-state-only-prefill).
  Skip unused final-layer output while committing KV, QSA and earlier state.
  On X2, all 248,320 continuation logits matched after 1,024 prefix IDs;
  reservations released. No serving speed claim.
- [x] [Qwen4 Q8 compact retained CPU readout](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-compact-retained-readout).
  Exact packed retention saved 64.7 MiB and admitted the previously
  refused 256-slot session at 3 GiB. All 119 readouts matched Haswell
  through stop and reservations returned to zero. Streaming stays default.
- [x] [Qwen4 Q8 native text conversation](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-q8-conversation).
  Structured count and SDK generation matched llama.cpp on 57 prompt IDs
  and 119 visible bytes through stop. A separate short raw session overlapped
  the conversation; both used 2,048-slot capacities in a 3 GiB host budget.
  Eleven focused `qwen4` model tests and all 13 `scripts/check.sh` phases
  passed under `native-gpu.py --require-private-network` on L5.
- [x] [Qwen4 Q8 concurrent occupied contexts](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#concurrent-2k-q8-conversations).
  Two independent ~2K histories reached correct answers and natural stops
  at 3 GiB on X2. Both were fully populated together; ~34 min to first token
  is a fit result, not interactive readiness.
- [ ] **Qwen4 beyond private CPU generation.** Assess product eligibility:
  broader output quality and concurrency, interactive latency and product
  presentation/delivery. Reuse accepted cancellation and lifecycle
  checks where unchanged. Tools, typed reasoning history and other modes
  are outside this path. [Independent Q8 state](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-independent-sparse-sessions)
  is scoped to the CPU engineering history. Qualify scheduled GPU execution
  separately. Keep public `run` and `serve` off.
  Defer Flash-Next; derive its own roles and geometry rather than aliasing
  Qwen4. See [device and model follow-ups](../cpu-gpu-optimization/TODO.md#quantized-rocm-and-qwen4-35b-a3b).

Reuse accepted operators, controls and real inputs. Defer comparisons
until the [implementation pass](#implementation-order) is complete.
L5 vLLM 0.33.0 has no matching Qwen GGUF route and the CPU lacks
AMX-FP8 for W8A8.
Use GGML for GGUF math; do not infer parity across formats.

## Quantized execution — 13 Dec

- [x] [X2 resident Q8_0 and mixed Q4_0](evidence/ROCM_RESIDENT_GGUF_2026-12-14.md):
  original Qwen3.5 0.8B GGUFs, device activation fusion, wide KV
  transport, short logits/state and uncached Everyday/Standard diagnostics.
- [x] Trace Q8_0 Standard CPU vs HIP: GDN update at input 588 rounded
  twice. Shared exact fused arithmetic restored all logits and state
  at 129 sampled positions through the previously divergent output 64.
  Corrected HIP vs ReferenceV1 CPU: 22/22 responses, 1,369/1,369 IDs;
  both original sources and healthy/unknown retirement checks passed.
  Same-input llama.cpp CPU: ReferenceV1 62/64 Standard decisions;
  diagnostic Log1p matched all 66 complete vocabularies bit for bit.
- [x] [Q4_K_M on X2](evidence/ROCM_AFFINE_K_2026-12-14.md): original 0.8B
  Q4_K/Q5_K projections × signed Q8_K, existing Q6_K/Q8_0.
  Both factors charged. Short, Everyday and Standard: 11 responses,
  419 IDs exact vs CPU including controls. All logits, observed layers
  and 42 domains exact at 27 Standard histories. Replay, retirement and
  all 13 workspace gates passed. Faster llama.cpp HIP continuations differ.
- [x] [Mixed Q2_K/Q3_K on X2](evidence/ROCM_AFFINE_K_2026-12-14.md#mixed-q2_k-and-q3_k):
  11/11 responses and 690 IDs matched CPU. Logits, observed layers
  and all 42 domains exact at 26 Standard histories. Requantized
  diagnostic only: repetitive output, slow prefill.
- [x] [Q1_0/Q2_0 × Q8_0 on X2](evidence/ROCM_AFFINE_K_2026-12-14.md#q1_0-and-q2_0):
  short logits and 42 domains exact; 14 responses and 820 IDs matched
  CPU through Standard. Execution only: poor output, slow prefill.
- [x] [IQ4_NL/IQ4_XS on X2](evidence/ROCM_AFFINE_K_2026-12-14.md#iq4_nl-and-iq4_xs):
  short logits and all 42 domains exact. 14 responses and 585 IDs
  matched CPU through Standard. Same-file llama.cpp HIP faster;
  all six engineering continuations differ.
- [x] [Native packed rows](evidence/ROCM_PACKED_ROWS_2026-12-14.md):
  Q8_0, Q4_K, Q5_K, Q6_K with compatible sibling pack reuse. Multi-row
  projection verified separately from token-serial GGUF serving.
- [x] [Causal HIP prefill](evidence/ROCM_GGUF_PREFILL_2026-12-14.md):
  eight consecutive positions, original Q8_0/Q4_K_M, last-row readout.
  Full logits and 42 state domains exact across tiles and split replay.
- [x] [Direct HIP attention](evidence/ROCM_GGUF_DIRECT_ATTENTION_2026-12-14.md):
  QK and PV over the private FP32 planes. Exact logits and 42 state
  domains through the 256-token padding transition on both originals.
- [x] [Fused HIP recurrence](evidence/ROCM_GGUF_GDN_2026-12-14.md):
  one Wave32 per FP32 state column. Exact single-rounding update,
  both dots and private proposal checks. Both originals match the CPU
  through tiled prefill, scalar decode and replay.
- [x] [Ordered HIP softmax and gates](evidence/ROCM_GGUF_ORDERED_F32_2026-12-14.md):
  causal rows, SiLU, sigmoid, convolution, GDN coefficients and
  producer checks. Both originals exact through replay.
- [x] [Prompt rows and private KV](evidence/ROCM_GGUF_PROMPT_ROWS_2026-12-14.md):
  ordered RMS, residual, direct RoPE and incremental private writes.
  Both originals exact through the PV boundary, split prompt and replay.
- [x] [HIP matrix prefill and vector decode](evidence/ROCM_GGUF_MATRIX_2026-12-14.md):
  share weight fragments across four columns, compact activation records,
  merged row checks and 16/8-position tiles. Both originals CPU-exact
  through 32 positions together, split replay and 16+8 tail readout.
- [x] [TQ1_0/TQ2_0 × signed Q8_K on X2](evidence/ROCM_GGUF_TERNARY_2026-12-14.md):
  shared packed matrix and vector projections, tied Q6_K. Both local
  requantizations matched CPU logits and all 42 state domains through
  split prefill, the PV boundary and replay. No text quality claim.
- [x] [Packed Q5_0/Q5_1 on X2](evidence/ROCM_GGUF_Q5_2026-12-14.md):
  mixed Q8_0/Q8_1 activation partners in one diagnostic. Bitwise CPU
  logits and state, replay, cancellation and completion coverage.
- [x] [IQ1/2/3 and MXFP4 on X2](evidence/ROCM_GGUF_GRIDS_2026-12-14.md):
  seven grid formats and MXFP4, one projection each in a Q8_0 mix.
  Bitwise CPU logits and state at 512/4096; no embedding extension.
- [x] [Compile-time HIP source hashes](evidence/ROCM_HIP_LAUNCH_HASHES_2026-12-14.md):
  original Q4_K_M and Q8_0, bitwise CPU logits and state at 512/4096.
  Same launch counts; less host work per launch.
- [x] [Split GGUF windows](evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md):
  authenticated family and shard-local extents; all 320 tensors match
  the approved Q8_0 original and upstream merge. Synthetic 160,003,584-row
  lookup: 262/262 exact reads, including 4 and 8 GiB crossings.
  All 13 private workspace phases passed for this unscaled baseline.
- [x] [Qwen4 text roles and PLE](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#source-and-lookup-controls):
  typed split metadata and independently digested config; 256 exact
  diagnostic indices and synthetic Q4_0 gathers with rollback.
- [x] [Qwen4 causal indexer](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#causal-indexer):
  grouped state and rollback, 2,051/2,052 boundary, 4,623 exact GGML
  scores. Earlier-index tie policy; PyTorch can differ on ties.
- [x] [Qwen4 residual streams and experts](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#residual-streams-and-experts):
  grouped RMS, gated injection and readout, dilated PLE and selected
  expert planes plus shared gate. Synthetic residual path only.
- [x] [Qwen4 text traversal](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#transactional-text-traversal):
  GDN, selected KV and residual stack under one session root. Synthetic
  logits and rollback verified. [Native token protocol](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-token-protocol)
  verified on raw text and one high-effort prompt.
- [x] [Scaled split PLE](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#scaled-lookup):
  same-family F32 scalar after gather. Q4_0 and F8_E4M3 controls;
  no bare matrix, parameter or transfer access to the pair.
- [x] [Bounded CPU generation](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-cpu-generation):
  source-bound native text, state-only chunks and greedy byte feedback.
  Synthetic stops, length, cancellation and refused-allocation retry.
- [x] [Retained CPU state](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-state-admission):
  atomic KV/QSA and recurrent admission separate from bounded scratch.
  Synthetic 8,192 / 16,387 capacity, 17 tokens run, rollback and release.
- [x] [GDN gate correction](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#gdn-output-gate-correction):
  sigmoid after RMS, SiLU convolution. All 272 synthetic logits within
  1e-5 of the corrected Transformers-based control.
- [x] [Split dense projections](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-dense-projections):
  authenticated scalar and row scales, tiled FP8 trunk and untied output,
  Q8_0 indexer and NVFP4 readout dot. Synthetic CPU controls only.
- [x] [Routed expert scales](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#routed-expert-scales):
  original selected ID and absolute output row; merged and separate
  projections. Three GGML layouts and synthetic split replay matched.
- [x] [Native text streaming](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-text-streaming):
  one admitted buffer, at most three pending bytes. Synthetic split
  generation retained raw IDs, both stop rules, length and retry.
- [x] [Resumable prompt ingestion](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#resumable-prompt-ingestion):
  yield between logical batches. Cancellation or refused admission
  preserves the committed prefix for retry on the same stream.
- [x] [Paired cache snapshots](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#paired-cache-snapshots):
  independently approved native files and split GGUF through synthetic
  CPU streaming. No compatibility fallback or product grant.
- [x] [CPU GGUF input reuse](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-gguf-input-reuse):
  split tiles and Qwen4 siblings share compatible packs.
- [x] [CPU source GDN](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-source-gdn):
  shared AVX2/FMA recurrence and dots. Both Qwen3.5 originals retained
  all logits and final state; synthetic Qwen4 replay passed.
- [x] [CPU attention values](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-values):
  dense and selected slabs share a grouped FP32 reduction without
  transposing the history. The caller still specifies the padded span.
- [x] [Bounded prompt gathers](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-prompt-gathers):
  one private proposal across authenticated embedding and PLE windows.
  Synthetic replay, late failure, retry and release passed.
- [x] [CPU foundation sweep](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-foundation-sweep):
  328 selected tests and 13 isolated workspace phases passed. The earlier
  ReferenceV1 path trailed llama.cpp at 1K/2K and greedy outputs differed.
- [x] [CPU prompt batches](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-prompt-batches):
  layer-major Qwen3.5 prefill, causal private state, one publication.
  Direct and windowed projections share the same CPU implementation.
- [x] [Native quantized matrix prefill](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#native-cpu-matrix-prefill):
  four positions share packed blocks across eight x86 codecs.
  Original Q4_K_M and Q8_0 prefill matched the batched row dots bitwise.
- [x] [CPU matrix–vector decode](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-matrix-vector-decode):
  packed Q8 activations, K-block scale shuffles and vector gates.
  Both originals retained exact Rust logits and state in short forwards.
- [x] [Tuned CPU comparison](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#tuned-cpu-comparison):
  328 extended checks passed. At 1K/2K both originals still lag
  llama.cpp. Diagnostic Log1p matched serial llama.cpp at 1K.
  All 13 isolated workspace phases passed on the assembled CPU changes.
- [x] [Split prompt batches](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-prompt-batches):
  Qwen4 reuses authenticated windows across positions and groups
  selected experts. Synthetic 32 + 2 replay matched serial logits;
  bad-plane rollback and retry passed.
- [x] [Grouped CPU attention](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-grouped-attention):
  both originals took 23–44% less time to prefill at 1K/2K, with
  bit-identical final logits and all 42 state domains in both orders.
- [x] [Packed CPU projections](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#packed-cpu-projections):
  share weight stripes and Q8 preparation across direct and windowed
  paths. Preserve first-maximum ties, signed extremes and tile tails.
- [x] [CPU GDN heads](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-gdn-heads):
  validate the complete private bank once on the direct path. Preserve
  tiled Q/K order, convolution history and per-head RMS rounding.
- [x] [Assembled CPU comparison](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#assembled-cpu-correctness):
  330 extended controls and all 13 isolated workspace phases passed.
  The former default diverged on both originals at both lengths.
- [x] [GGML CPU default](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#ggml-cpu-default):
  Qwen3.5 0.8B Q4_K_M and Q8_0 at 1K/2K matched unmodified batched
  llama.cpp on all 432 decisions including stops and 107,274,240 logits,
  with whole prompts and 31-token scheduler slices.
  Use logical prompt extent for PV and K dots. Explicit ReferenceV1
  retains vector arithmetic, provider checks and checkpoint identity.
- [x] [Qwen4 logical GGML prefill](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#logical-ggml-prefill):
  split dense and expert reductions, masked KV lanes, single-output
  crop and 512 + 1 greedy streaming. Synthetic and operator controls only.
- [x] [GGML projection corrections](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#ggml-projection-corrections):
  Haswell dense vs routed floats, no-repack Q4_0, all 13 tiled K/IQ
  reductions. Explicit vector reference and provider controls retained.
- [x] [Native text supplier](../model-acquisition/README.md#explicit-components):
  one pinned quartet for both roles. Split resolution, managed publication
  and offline reopening passed on synthetic data.
- [x] [Qwen4 acquisition](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q4-snapshots):
  verified both Q4 parts and all four native assets on X2 only, separate
  40 GiB managed cache.
- [x] [Short Qwen4 CPU composition](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#corrected-short-cpu-traces):
  912 tensors, native prompts, retry and streaming. Corrected BF16 dense
  and F16 PLE arithmetic. Exact Haswell logits, routes, recurrent state,
  lookup history and KV append values on the checked scope.
- [x] [Qwen4 sparse CPU continuation](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#multi-batch-sparse-continuation):
  X2, 512 × 4 + 3 then feedback. Tied expert order, all 20 readouts
  and all sparse masks matched through 2,066. No general tie claim.
- [x] [Owned Qwen4 generation](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#generation-across-worker-yields):
  retain the original admitted assets and private root across yields.
  Shared presentation separately honors model-defined stop decisions.
- [x] [Private Qwen4 CPU scheduler](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-scheduler-composition):
  one admitted prompt, complete logical batches and checked native
  feedback. Both stops, usage, backpressure, cancellation and release.
- [x] [Fresh sparse prefill](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#multi-batch-sparse-continuation):
  2,083 journal IDs, final readout and seven feedback steps exact on X2.
- [x] [Cross-tile CPU expert dispatch](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#cross-tile-expert-dispatch):
  group routed rows before bounded projection. Preserve logical counts,
  rank order and admission.
- [x] [Private CPU preparation](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-cpu-preparation):
  verified the approved pair, bounded context and shared host admission
  through to scheduled output and release on X2.
- [x] [Private SDK task lifecycle](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-task-lifecycle):
  runtime limits before cache IO, active cancellation, retry, shutdown
  and delivery from the retained result on X2.
- [x] [Framed natural stop](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#framed-natural-stop):
  X2 CPU, 27 prompt IDs, 101 visible, 454 bytes. SDK usage and release
  passed. Independent Rust and Haswell runs matched all 102 decisions
  including 248046 and all 25,328,640 FP32 logits.
- [x] [Retained CPU readout](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-cpu-readout):
  shared authenticated projection tiles, opt-in on Qwen4. Matched all
  streamed logits through stop and reduced logical feedback reads by 12%.
- [x] [Private SDK readout admission](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-readout-admission):
  3 GiB, live session refusal under pressure, retry and release.
- [x] [Full-batch retained prefill](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#full-batch-retained-prefill):
  512 + 30 prompt IDs, four matching selections, 17 bytes and release.
- [x] [Qwen4 UD-Q8_K_XL](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-text-composition):
  paired snapshots, 512 KiB scans and streamed CPU generation on X2.
  Haswell matched all 119 decisions through stop, 29,550,080 FP32
  logits and 534 output bytes on the same 27-ID frame.
- [x] [Extent manifest preflight](evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md#extent-manifest-preflight):
  reject oversized indexes before scanning any shard. X2 Q8 refused
  256 KiB and accepted 512 KiB with unchanged caps and authentication.
- [x] [Q8 private CPU SDK](evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-private-sdk):
  same-runtime retry, live pressure refusal, cancellation, framed stop,
  shutdown delivery and release at 3 GiB. Streaming, not retention.

- [x] [Packed GGML CPU weight families](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md):
  all 24 without external scales, including K, IQ and TQ.
  Eight derived Qwen diagnostics: same-input projections exact,
  faster full forwards, portable/selected logits and state identical.
  Not a quality grant. ReferenceV1 Q2_K and TQ free tokens differed from llama.cpp.
- [x] Isolate short-trace GGUF drift: GDN softplus rounding. Opt-in
  `GgufSoftplus::Log1p` matched every logit and greedy ID on the eight
  diagnostics and both published GGUFs. Checkpoints still require
  ReferenceV1. See the same [comparison](evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md).
- [x] [Dense external scales](evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md):
  NVFP4 × Q8_0, F8_E4M3 × F32 and optional Q8_0 scaling. CPU source
  projections, including the AXERA NVFP4 readout. Q8_1/Q8_K remain
  activation-only.

- [x] [Q4_0/Q4_1/Q8_0 CPU and scaled FP8 operator](evidence/CPU_PACKED_QWEN_AND_FP8_2026-12-13.md).
  Real mixed Qwen3.5 0.8B/2B: all logits and final 42 domains exact
  vs portable CPU, faster short decode. E4M3FN checked against PyTorch;
  authenticated synthetic scale grid only. No FP8 CLI route.
- [x] [Q4_K_M and Q8_0 CPU execution; real FP8 weight-only check](evidence/CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md).
  All 187 quantized matrices per GGUF checked against GGML during
  forward. Portable/selected full logits and 42 final domains exact.
  Independent short-trace top-1 matched; ReferenceV1 logits differed.
  CPU CLI also completed the 1033/2063-token engineering prompts.
- [x] [Surogate W8A8 CPU forward and BF16 exceptions](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md).
  Authenticated single file, 150 ordered projections exact on real
  inputs. Faster BF16 tied head and packed dynamic rows. Independent
  roots, stale/foreign refusal and source release checked.
- [x] [Ordered FP8 CPU replay and recovery](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-replay-and-recovery--16-dec).
  Both aligned and independent greedy runs matched 39/39 complete
  vocabularies. All 42 state domains exact on each free step.
  Mid-token cancellation, retry, rewind and stale refusal passed.
  The separate PyTorch `bmm` reduction matched 37/39 top-1.
- [x] [Longer FP8 CPU replay and state fit](evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-context-and-state-fit--16-dec).
  132/1,029 prompt IDs → 185/1,156 consumed. Exact ordered comparison:
  332,997,120 logits and 924 sampled domains. Cancellation, rewind and
  retry passed. Preflight rejects 4,640 positions before embedding.
  All 13 isolated workspace phases passed on the assembled changes;
  no physical GPU run. This replay predates physical state admission.

## Shared execution terminology and earlier HIP comparisons

Current source-backed Qwen execution terminology is `forward`: model semantics are
`QwenForward*`, authenticated source authority is `ForwardSourceSeal`, and CUDA mechanics
are `cuda_forward` / `CudaForward*`. Text execution now uses the semantic pipeline
`InvocationInput -> BoundInvocation -> TextInvocation`; live owners are `ResidentText*`,
with backend body `text_execution` and observation `TextFrame` / `TextObserver`. Committed
model-selected feedback is `autoregressive`: active runtime ownership and APIs use
`Autoregressive*` / `autoregressive_*`. Complete state coverage is named `all state domains`,
complete model execution `full model`, complete layer coverage `all layers`, and complete
vocabulary coverage `full vocabulary`; none encode current Qwen dimensions. Historical
milestone text below retains the names that were current when those checkpoints were written. Fixed 47-token qualification uses `prefill47`
in identifiers and **prefill 47** in prose; decode continuation is named by explicit bases/frontiers.
Fixed-prompt benchmark lifecycle uses the explicit **eight-session benchmark profile** /
`EightSessionBenchmark` (with `TwoSession` for the smaller lifecycle).
The four-token equal-frontier prefill chunks below describe a specific
schedule, not a general CPU or GPU batch size.

See the [current performance baseline](../../docs/CURRENT_BASELINE.md).
It supersedes older timing/evidence chronology for performance decisions. Preserve
accepted source/operator/state/lifetime contracts and reusable primitives, but do not
repeat old benchmark/evidence administration.

## Priority reset — 24 Nov: native matrix execution

The ~12–15x X2 C8 gap is not a launch-count or scalar micro-optimization problem.
Attack the largest wall-time component and measure real-model throughput early.
Keep exact-reference arithmetic available; do not force production hardware GEMM
to reproduce the CPU AVX2 reduction tree. Separate numerical identity is required
for native projection (BF16 inputs/outputs, FP32 accumulation), without weakening
the source, physical owner, state/root, completion or cancellation contracts.

- [x] Native RDNA wave32 BF16 WMMA primitive (e80216b0, 591913f5): same HIP
  compilation/actor, strided tails, BF16 round and status, physical gfx1151 mapping
  check passed. Multi-row shape speedups 0.87–7.10x, B1 mixed; retain reusable,
  no production selection.
- [x] Tuned rocBLAS GEMM provider (7b37d338, 9b9e4996): original prepared native
  set, actor/stream and write scope, explicit 64 MiB resident scratch, BF16 packed
  output. Four actual lifecycle cycles passed, 6144x1024 by 128 rows averaged
  0.094436 ms versus 1.934770 ms scalar (~20.5x); all 786432 outputs verified per
  cycle. Provider caches persist in the HIP context after handle destruction;
  original persistent context envelope remains charged until process exit.
- [x] Explicit native HIP source/cohort execution: `312bbccd`, `58a10d3c`.
  Authenticated finite upload, once-admitted workspace, existing actor and
  publication authority; complete resident GEMM, shared source/cohort consumer.
  Actual 0.8B/2B C8 30.978/23.737 tok/s and 27B C1 1.979 tok/s, all expected
  IDs/replay/lane invariant and clean retirement. Native CLI and SDK opt-in,
  exact reference route preserved. See CURRENT_BASELINE.
- [x] Native GDN dense products: `6c31363d`, six strided-batched FP32
  GEMMs, existing epilogue semantics, shared original provider workspace.
  Physical batched layout qualifier and actual 0.8B/2B C1/C8, distinct
  continuation and 27B C1 pass; C8 reaches 39.778/29.088 tok/s and 27B C1
  reaches 2.201 tok/s with clean retirement. Original exact
  source kernels remain reusable.
- [x] Shared dense operation seam: `e1901b16` places compact row-major
  `Gemm` / `UnitLowerSolve`, precision, transpose and checked byte extents
  in core; GPU commands borrow exact views. HIP lowers both projections and
  chunk GEMMs through one borrowed adapter on the admitted native set and
  workspace. `79a9073a` moves existing owned CUDA BLAS adapter to the same
  GEMM descriptor (diagnostic consumer, not ordinary execution selection).
  `9a571088` handles original input validation before a read/write RHS is
  claimed by the new write scope; the provider lifecycle qualifier passes
  all prior GEMMs and the in-place unit-lower solve. No new owner, runtime
  registry or virtual dispatch.
- [x] Native unit-lower solve on the common dense provider; V2 numerical
  identity, original guarded solve retained in V1 and exact source.
  `9a571088` physical model C1/C8 means0.8B123.070/549.986ms,
  2B281.740/775.460ms, 1.2–8.8% lower vs retained V1. Expected IDs,
  replay/lane invariance, actual state-only continuation and exact canary
  pass. 27B C1 at68GiB1346.401ms/2.228tok/s exact expected tokens/replay,
  all physical owners retire. Same workspace and original per-session state
  ownership. Combined GPU feature gates and CPU Clippy pass; full gate
  still stops at the existing CPU cache admission assertion.
- [ ] Phase 3 (ROCm): replace whole reference row-wise/attention
  stages (normalization, gated activations, QK/rotary, attention) with mature
  native implementations where available. Re-profile actual V2 C8 and cached
  decode, share compatible independent rows, keep actual state/position
  semantics. Then amortize large dispatch regions using existing graph/actor
  ownership, including device-resident sampling. No scalar microtuning
  campaign or general speculative provider registry.
  P3D post-P3C exploratory X2 trace localizes C8 decode: ~49.72ms
  incremental device-kernel sum/8-output step, BF16 BBS18.43ms,
  two GDN key reductions12.86ms, vs 1.66ms at C1. First-output C8
  convolution40.85ms, normalization16.60ms. Instrumented shutdown
  rejected; diagnostic only. Ordinary C8 prefill already shares the 187 weight
  projections; don't change the scheduler to address private per-layer work.
  Next decode latency target: the **weight projections**. In the original 2B
  cached C8 frame, native/vLLM weight time was 31.07/26.21 ms; at C1 it was
  28.96/17.77 ms. vLLM uses skinny split-K at C1 and ordinary GEMMs over
  merged weights at C8. Do not copy its reduction order into V2. On authentic
  layer-0 gate/up, a default row-merged GEMM saved ~68 µs per pair at both
  widths with 552,960 sampled BF16 words exact. Before selecting: prove the
  admitted provider's actual per-row K order (including any stagger, split-K
  and tail) across the two descriptors, then price one shared immutable
  parent with authenticated member subviews; no second weights copy. If
  equivalence cannot be established keep the ordinary GEMMs. Independently
  screen an output-channel-parallel, full-K skinny projection at C1 with the
  original pitch/order. Unequal-M remains open; do not use the rejected
  hipBLASLt 128×48 tile or add a batching wait.
- [x] Batch cached private attention, fuse cached GDN coefficients and carry
  compact gate/up through FFN on X2. Original 2B, 47+16: D8 **988→736**
  GPU executions vs vLLM 389; delivered ITL 43.01→41.39 ms vs 29.44;
  all-offered C8 150.45→162.49 tok/s vs 229.18. Both TTFT and ITL improving
  is not claimed for C1 (TTFT +1.98 ms). Exact state/logits, private frontiers,
  finite/status checks and fallback retained. [Matched comparison and separate
  weight diagnostic](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-selected-cached-decode-on-original-2b).
- [x] `55bebbf0`: compare original Qwen3.5-2B on X2 with optimized vLLM and screen
  shared prefill kernels. At offered C8, 47+1 actual executions
  2,677→1,403 vs vLLM 1,334 (1+7); cached B8 stays 988 vs 389. The combined
  candidate improves both 47+3 TTFT pairs but loses 7.79% pooled (one real
  split). Retain reusable embedding, convolution, GDN and rotary kernels
  without a serving selector. [Counts, split and serving results](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-shared-prefill-on-original-2b-not-selected).
- [x] `216a04a8`: screen a bounded, source-exact negative exponential in the HIP Gram
  epilogue. Exhaustive CPU and gfx1151 direct/Gram, original state/logits,
  nonzero-prior withholding, tight admission and actor retirement passed.
  Device Gram 3.799→1.146 ms. C8 47+1 pooled 58.97→61.36 tok/s with lower
  TTFT in both pairs, but C1 47+1 pooled 23.54→17.44 over all offers.
  Keep the reusable bounded primitive and regression, **no serving caller**.
  See [baseline](../../docs/CURRENT_BASELINE.md) for all six cells.
- [x] `5b088337`: screen two-pass GDN prefill RMS on the original packed geometry.
  **Do not select for serving.** C8 47+1 pooled rose 0.33% but median wave
  p95 TTFT was flat and one of two load pairs worsened. The reusable inverse
  and vector tail remain available with checked views and a bitwise/sticky
  status differential. No extra production catalogue entries, selector or
  device bytes. [Six-cell comparison and numerical scope](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-two-pass-gdn-prefill-rms-not-selected).
- [x] `592e7664`: rejoin one-token native HIP V2 decodes at different committed frontiers.
  The unchanged worker ran 59 mixed width-eight steps per causal 1+7 wave
  instead of zero. C8 47+64: **100.71 → 250.01 tok/s pooled**, delivered ITL
  **77.59 → 26.30 ms**. Genuine 31/47 prefixes matched same-width aligned
  logits, feedback and all state domains; cancellation, retry and tight dense
  fallback passed. Not an aligned speedup: simultaneous 47+16 pooled lost
  3.45% with one split. [Serving and qualification](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-decode-requests-at-different-committed-positions).
- [x] Batch eight actual private cached GDN updates on one grid without
  packing state. Prepare padded chunk operands directly, reuse ordered row
  decay, and fuse source RMS without reassociation. Keep ordinary root clears
  (`be352353` only retained the device primitive). C8 47+16 across 50 offered
  waves/arm: **215.88 → 231.62 tok/s pooled**, **229.21 → 246.28 median**;
  the original ten-wave pooled result was negative. Exact state/logits,
  withholding, dense fallback, four actor retirements and complete gate passed.
  [Six cells, fixed confirmation and profile](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-private-gdn-cohorts-and-ordered-row-normalization).
- [x] Measure and eliminate the host upload for fresh private root clears on
  the original HIP actor. **Do not select for serving:** eight roots × 48 device
  fills replaced 349.5 MiB of host zeros, but all 30 offered C8 waves split in
  the combined trial. Retain the checked full-plane zero primitive only. No
  queue delay or zero-prior shortcut. [Trace and ordinary comparison](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-device-local-fresh-root-clear-not-selected).
- [x] Qualify equal-shape BF16 pointer-array GEMM on the stock gfx1151 actor.
  **Keep `de32a7fe` serving.** Both members exact in all 30 primitive cells;
  source state/logits/withheld roots matched. The actual C8 prefill and cached
  census fell **187 → 139 BF16 dispatches**, but 47+16 gained just **0.58%**
  at the median and pooled **229.56 → 177.11 tok/s** across all offered windows.
  Retain the reusable operation, device transport and race-safe page holds;
  remove the model selector. [All six cells and split-wave scope](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-paired-bf16-projections-not-selected).
- [x] Share input packing and widen results into source-declared output columns
  (`ef3378af`). Keep each original GEMM. On native gfx1151 use 128-byte weight
  row padding only with the inspected provider, complete physical bindings and
  sufficient room after roots, packets and the working cohort. Tight 8,466 MiB
  keeps the dense width-eight path. Four matched ordinary loads, original 0.8B:
  C8 47+16 **200.99 → 228.89 tok/s**, C1 **41.70 → 47.98**; no vLLM parity
  claim. See [rates, numerical scope and physical high water](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-shared-projection-input-and-pitched-resident-weights).
- [x] Mixed production CLI and HIP qualification build (`ad4797bb`): initialize
  the absent CUDA cohort workspace in both singleton diagnostic constructors.
- [x] Tile Conv4, write private GDN solve operands in place, and fuse full-call
  softmax/PV on compact score rows. Two prepared kernels per attention tile;
  original BF16 probability rounding, ordered dots, masked-input checks and
  full KV backing preserved. Exact C1/C8 logits/state and split continuation;
  C8 47+3 TTFT **176.03 → 152.56 ms**, 47+16 **189.24 → 200.54 tok/s**.
  [Matched serving, vLLM comparison and scope](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-compact-full-attention-and-gdn-prefill-original-08b).
- [x] Batch cached GDN preparation and epilogue over aligned V2 decode requests.
  The recurrent tiles still consume immutable private priors and write disjoint
  candidates. Preserve the per-call sigmoid tail and sticky failure status;
  no new scratch or catalogue specialization. Across ten offered waves per arm,
  C8 47+16 improved **154.86 → 189.53 output tok/s**, median delivered interval
  **41.94 → 33.07 ms**, compact step 2,816 → 1,682 dispatches. Grouped-vs-private
  operator across nine geometries, original C1/C8 full logits/state and
  withheld append and all 13 isolated workspace phases passed. [Serving comparison and C1 limits](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-batched-triangular-factors-and-cached-gdn-original-08b).
- [x] Batch the off-diagonal TRTRI products across independent matrices on
  the inspected rocBLAS 7.2.4 path. Keep the two diagonal inversions, original
  multiply order and distinct TRSM-EX solves; use existing packed padding for
  the temporary and restore it to zero. The `d03afce1` C8 prefill trace spent
  24.35 ms across 4,608 per-head products. The factor and both solutions matched
  on 35,389,440 FP32 words over 12 head/cohort geometries. In a separate ordinary
  screen, factor-only C8 47+1 TTFT improved **193.94 → 177.37 ms**, and 47+3
  throughput improved **85.17 → 91.29 output tok/s**. No extra device memory.
- [x] Prepare exact FP32 SiLU values for all finite BF16 gates on native
  gfx1151. Conv4, FFN and GDN retain their distinct BF16 rounding boundaries.
  Meter the optional lookup, preserve private/packed admission and use direct
  arithmetic if the table or host FP controls do not fit the contract. Selected
  vs. `a8d12235` in counterbalanced ordinary serving: C8 47+16 **116.36 →
  154.96 output tok/s**; C8 47+3 TTFT **238.10 → 191.70 ms**. Full BF16 domain,
  full logits, distinct-lane state and withheld append passed. Final cold guard
  retained the table at 24 GiB (C8 47+16 **154.32 tok/s**); all 13 workspace
  phases passed. [Matched results and limitations](evidence/PERFORMANCE_HISTORY.md#5-dec--x2-rocm-prefill-and-cached-decode-original-qwen35-08b).
- [x] Use native FP32 on the normal-valued path inside the gfx1151 cached GDN
  tile. Products and sums still round separately, in the same 16-term subtotals
  and eight-term carry. Exceptional cases retain the original arithmetic.
  The physical tile differential passed, including signed zero and gradual
  underflow. On top of the host range change, C8 47+16 improved **134.17 →
  143.21 output tok/s**; median delivered interval **48.08 → 43.81 ms**.
- [x] Remove quadratic host alias validation from resident flights. Resolve
  each live lease once, then sort physical ranges and reject overlapping
  neighbors. Preserve disjoint priors, candidates, workspace and the separate
  in-flight hazard check. On original X2 0.8B C8 47+16, host change alone
  improved **116.64 → 134.17 output tok/s**, with median delivered token
  interval **57.04 → 48.08 ms**; same GPU commands and outputs.
- [x] Batch native gfx1151 GDN prefill over independent request × head groups;
  preserve the ordered private histories and candidate roots. Cold-prepare
  actual solve geometries and charge the optional arena only after ordinary
  buffers and roots fit. Tight-quota C8 retained its width on the private
  fallback. At C8 47+3 the counterbalanced pre-allocation-check comparison
  improved **248.04 → 238.86 ms**, **65.79 → 67.67 output tok/s**. Selected
  build, separate load: **236.23 ms / 67.94 tok/s**. State, full logits, split
  append/retry and vendor batch arithmetic passed on the unchanged math.
  All 13 isolated workspace phases passed on the selected build.
  [Serving comparison and profile limits](evidence/PERFORMANCE_HISTORY.md#5-dec--x2-rocm-cross-request-gdn-prefill-original-qwen35-08b).
- [x] Honor the prepared executor's frontier contract when forming decode waves.
  Original 0.8B gfx1151 serving completed 0/8 requests on alternating 46/47
  prompts before the fix; afterwards 40/40 timed simultaneous and 40/40
  staggered requests matched their respective singletons through three commits.
  CUDA keeps unequal-frontier decode; no new scheduler or retry policy.
- [x] Reuse the packed triangular factor within one native GDN prefill chunk.
  Both original-shape RHS solves, copybacks and finite checks remain. Borrow
  dead private scratch on the original actor/stream. Cold-check the loaded
  rocBLAS versioned object, numerical-check mode, available symbols and required
  workspace; ordinary TRSM remains the fallback. Factor-only vs `8d363d3a`:
  C8 47+3 TTFT **281.22 → 263.44 ms**, output **60.42 → 63.12 tok/s**. Both RHS
  matched ordinary TRSM on 16/32/48 heads. Original 0.8B C1/C8 matched full
  logits and every state domain; withholding a split append left all 336 prior
  domains intact before retry. No extra admitted bytes or decode change.
- [x] Parallelize native chunk Q/K normalization across 32 lanes per padded
  row/head. Preserve the four FP32 squares/adds per lane, group order, scaling,
  sticky status and zero padding. Scalar differential and original C1/C8
  full logits/state passed. Against the guarded factor-only arm, C8 47+3 TTFT
  **263.08 → 250.86 ms**, output **63.09 → 65.18 tok/s**. See the separate
  [factor and normalization comparisons](evidence/PERFORMANCE_HISTORY.md#5-dec--x2-rocm-gdn-prefill-original-qwen35-08b).
  Four actor lifecycle cycles retired cleanly; all 13 isolated workspace phases passed.
- [x] Reduce original 0.8B prefill latency on Linux gfx1151 native V2. Batch
  contiguous rotary positions per private prompt and compute independent Conv4
  token/channel windows in parallel. Reuse existing scratch, source arithmetic
  and publication; leave decode and other profiles unchanged. C8 47+3 client
  TTFT fell **329.67 → 282.29 ms**; rotary alone reached 299.91 ms. Full logits,
  greedy packets and all state matched after prefill, continuation and split
  prefill at nonzero base. Both operator differentials and the 13-phase
  isolated workspace gate passed. [Matched serving results](evidence/PERFORMANCE_HISTORY.md#5-dec--x2-rocm-first-token-latency-original-qwen35-08b).
- [x] Close the cached GDN update on Linux gfx1151 native V2. Each workgroup
  keeps 32 value columns of one private head in local memory from decay to
  final query reduction. Preserve the original eight ordered 16-term sums,
  FP32 operation boundaries, BF16 core rounding, sticky status, immutable prior
  and completion. Other profiles keep the scalar path; prefill is unchanged.
  Actual X2 differential passed on two and 48 value heads. On original 0.8B,
  control and selected V2 matched all 248,320 logits and 42 state domains per
  lane at C1 and distinct-lane C8; checkpoint continuation also matched. The
  [counterbalanced serving A/B](evidence/PERFORMANCE_HISTORY.md#5-dec--x2-rocm-cached-recurrent-update-original-qwen35-08b)
  improved C8 47+16 from 96.40 to 107.95 output tok/s. All 13 isolated
  workspace phases passed. No 2B/27B performance or device-memory savings claim.
- [ ] Phase 4 (CUDA): connect existing owned cuBLAS/cuBLASLt provider to ordinary
  resident projection/compatible dense products, not just reference diagnostics.
  Preserve existing native tensor-core/CUTLASS primitives; resolve fused lane
  divergence, and use FlashAttention/FlashInfer where appropriate. Benchmark
  actual correctness and C1/C8 on physical CUDA before wider selection.
- [ ] Phase 5 (Vulkan): evaluate reusable mature ggml Vulkan cooperative-matrix GEMM
  kernels (`VK_KHR_cooperative_matrix`, vendor cooperative-matrix2 where
  supported) under existing owned command/buffer lifecycle. There is no single
  portable cuBLAS-equivalent library; inspect actual BF16/FP32 capability,
  licensing, layouts and integration cost before selecting. Keep scalar and
  existing shader primitives. Do not silently cast or adopt a second engine.
- [x] Phase 3 (ROCm): restored pinned local optimized vLLM and
  initial paired 0.8B/2B/27B C1/C8 baseline coverage. 27B C1/C8
  post-region 54b2c910; small models pre-region. Current parity
  acceptance remains open; no new acquisition or repin.

### Native operator composition boundary

Phase 1 owns the common preparation and binding seam, including
[direct native-region lowering](../pipeline-composition/REGIONS_AND_PROFILES.md#source-ingestion-semantics-and-executable-lowering).
Phase 6 owns concrete MIGraphX, TensorRT, IREE and ONNX Runtime integration
([provider work](../FULL_IMPLEMENTATION_PLAN.md#6-optional-compiled-execution-providers--after-native-parity)).
Prefer native graph/network construction for MIGraphX/TensorRT; ONNX import
is independent. Native source formats and model definitions do not depend on
any external compiler. All phases retain the original resource/state owners.

- Bounded stateless dense source-template regions now derive typed ports from
  the original source-owned program; CUDA projection cold preparation owns
  the original region and packed matrix issuer, and HIP admission checks the
  same logical shape against F32 storage. Existing dispatch/reduction,
  state roots and physical completion owners remain unchanged. Accepted
  `82f895da`: assembled isolated gate, X2 HIP native C1/C8, exact C1 and
  distinct multichunk continuation, L5 CUDA C1 SDK replay and original
  physical retirement passed. See the composition TODO for remaining
  region capability/effect/lifecycle foundations.
- Prepared physical region ports now retain selected provider/mode, bounded
  row bands and explicit per-port storage; CUDA projection uses the contract
  in actual row lowering and HIP admission uses the widened F32 layout.
  Borrowed views check exact original lease range and physical alignment.
  Singleton/cohort ingress checks original plan issuer once. No arithmetic,
  dispatch policy, scratch allocation or publication changes. Accepted
  `0db60ede`: assembled isolated gate and bounded real Qwen 0.8B native,
  exact, continuation and CUDA C1 checks pass with original retirement
  (composition TODO).
- Provider-local resource requirements now cover actual native HIP workspace
  and CUDA projection/graph flight binding. The original service validates
  scratch Write authority, distinct opaque reservations and queue compatibility;
  captured replay retains its owner at launch, unknown capture retirement
  quarantines retained resources. No new numerical or serving selection.
  Accepted `77e8b4ae`: full isolated workspace gate, physical X2
  native/exact/continuation and L5 native CUDA C1 plus captured B2 graph
  lifecycle pass with original retirement (composition TODO).
- Source-template state domains now derive original writer/read edges and
  exact vector/paired-KV geometry in shared core. Native CUDA/HIP preflight
  selects existing physical formats and shares original typed lease plane
  binding. Stateful region ports distinguish committed vs provisional versions,
  bind original advance attempts and permit metadata-only original-layout
  handoff; paged staging, publication and numerical profiles remain unchanged.
  Accepted `262712f1`: full isolated gate, X2 native/exact/continuation
  and L5 native C1 plus C8 contiguous/paged state consistency pass
  (composition TODO).
- Bounded CUDA private-provider scope uses admitted scratch/opaque resources,
  exact same-layout device copies and two-way event dependencies through the
  original physical submission; captured attention's exact copy shares the
  driver transport. No public provider selection or new numerical contract.
  Accepted `6eae81c6`: physical certified GEMM/private copies and interrupted
  enqueue quarantine, event lifecycle, L5 native C1 and X2 native V2 C1/C8
  pass; full isolated gate passes (composition TODO). Internal bridge only,
  no wider provider eligibility.
- Prepared whole-text contract retains original source/plan, selected native
  mode, row band and producer observation capability. Borrowed phase-bound
  calls validate before credit/materialization; shared mixed-source cached
  singleton decode law applies to native singleton/cohort and region state
  handoff. HIP reads actual original producer sites; CUDA refuses unsupported
  observers before submission. Accepted `7e86aad7`: real producer observations,
  CUDA refusal/reuse, native/exact/continuation and paged/contiguous canaries
  and full isolated gate pass (composition TODO).
- Accepted `f4746c23`: shared capacity/headroom fit, explicit selected device,
  HIP original envelope before irreversible bootstrap and actual native
  executable resource report (model/context/state/weights/rows/cohort).
  Physical HIP refusal/retry, native/exact and CUDA singleton/paged/contiguous
  pass with original retirement; full isolated gate passes. No hot math
  change, post-submit fallback or new numerical profile. CUDA actual actor
  reservation remains post-Client.
- Accepted `7b36a879`/`0342e103`/`fdfb467f`: original authenticated
  window check and owned CUDA transfer shared by cold resident packing
  and streamed pages; immutable member binding once cold. CUDA singleton,
  decode and independent-prefill cohort projection transport unified,
  preserving original arithmetic/layout and direct resident leases.
  Real 0.8B B1 full logits/all42 and native B4 token/score/all42 match
  between resident/streamed fits in fresh contexts; known-completed
  cancel/discard/retry, SDK C1 and native HIP regressions pass. No new
  arithmetic/throughput claim or compiler-cap change (composition TODO).
- Accepted bounded parameter slice 687d9a24/06df027f/43928332/f4e09428:
  one exact Original/BF16 RNE/F32Exact materializer, portable padded layout,
  authenticated retained descriptor and direct resident lease, transient
  raw/conversion backing owned by original initialization. Shared logical
  Write avoids duplicate payload copy; no relaxation of strict native
  matrix/page transport. Real CUDA B1 full logits/all42 and native B4
  token/score/all42 resident/streamed, cancel/retry and host staging
  retirement, HIP V2 C1/C8 replay/retirement, artifact/convert tests pass.
  X2 HIP portable typed slice 1024/2048 matches existing CPU/PyTorch
  references and original retirement (test-only typed refusal correction).
  Full isolated gate: 2393 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.
  No new numerical profile or performance claim (composition TODO).
- 3ca16abd/a53a3446: ordered original region operands bind borrowed encoded
  references or authenticated window descriptors; CUDA and HIP cold matrix
  preparation reuse the exact check. Explicit compiled selection differs
  from native capture; original invocation, state and completion authority
  remain. Actual CUDA C1/HIP V2 C1/C8 pass; no new kernel or parity claim.
- 8eb17bc2: Qwen authenticated HF ForwardSource owns exact source/roles/geometry;
  selecting task/arithmetic retains the same owner and reservation. Common
  source metadata, GGUF family/format/geometry checks and actual HF/GGUF SDK
  registration preserve original source/physical ownership. Real CPU cache and
  HF-import/direct 0.8B/2B full vocabulary/all42, CUDA HF C1/GGUF and HIP V2
  C1/C8 pass. No kernel, codec or numerical-contract expansion.
- 9ae6dd1e/e06213a5: ordinary/pinned Linux CUDA pre-Client provider envelope
  adopts the original physical charge; exact PCI and actual live fit narrow
  unused credit without duplicate admission or kernel changes. Actual HF
  peer refusal/retry and pinned live fit, HF C1/GGUF and HIP V2 C1/C8 pass.
- cbd2c119/197c2e26: shared host scope backing and cold observation, actual
  HIP local VRAM intersection; lifetime source upper remains logical and
  actual next context reservation uses cold current fit. HF CUDA pressure/
  retry/C1/GGUF and HIP V2 C1/C8 + 32k refusal pass; no kernel changes.
- a6548863: ordinary/guarded Linux HIP adopts original pre-Client physical
  charge; guarded Vulkan exact selected adapter/local fit, same-domain
  placement with no cross-domain transfer. Actual shared portable HIP/Vulkan
  two-source healthy/unknown and peer refusal/retry; no kernel change.
- 1d5c4ada: optional production native GGUF CPU committed checkpoint
  reuses original state body and SessionAuthority; actual immutable
  source/geometry/numerical compatibility, original imported host backing
  and bounded atomic SHA256 file IO. Real 0.8B/2B full-vocab continuation
  exact and legacy diagnostic v1 bytes preserved. No kernel/cross-provider change.
- 804d4882/d9b25205: optional stable model-owned source semantic revision
  on original static plan; native HIP V2 F32 contiguous committed restore
  through exact prepared compatibility and original root pool/Ready.
  Actual HF 0.8B full-domain/full-vocab same/fresh-process continuation
  and unknown upload retention/fence pass; no kernel/cross-provider change.
- ebda04c4: graph-declared local/HF language loading reuses original
  source/target eligibility and registration, private router plus admitted
  exact plan before Ready. Real CPU 0.8B/2B mismatch/retry, CUDA GGUF
  distinct-owner chain and native HIP HF same-snapshot alias chain/C1/C8
  pass; no new family, codec or kernel.
- 7987f70a: ordinary local/cache GGUF cold location and held-source/
  family/target/context checks shared by direct CPU and SDK/graph
  preparation; exact cache digest and original verified raw ownership.
  Actual cached CPU/CUDA, existing local CPU/CUDA and native HF HIP V2
  C1/C8 pass. No new model/codec or kernel.
- 8e3b8993/33118f16: original plan and retained CUDA selected projection
  descriptions, exact physical ports/requirements and cold same-context
  provider compatibility, shared typed resident/streamed GEMM layout.
  Actual CUDA resident/streamed B1/C4 exact full logits/all domains,
  HIP V2 C1/C8 and private secondary-stream interruption pass.
- 3b5a520d/fc38db03/e1decff5: named Linux Vulkan original CubeCL
  service reuse and actual local VRAM preadmission; original exact
  Client and physical lease, actual peer refusal/race/warm and portable
  healthy/unknown. No kernel/profile or new learned model support.
- ce83cc18: actual captured source/profile/stream/receipt, cache/pin/
  service and successful cohort mode, no new owner/selector. Actual CUDA
  GGUF B2 fullV/all42, fallback, retirement/unknown fence and HIP V2
  C1/C8 pass; no new arithmetic or learned capture selection.
- Core descriptors express mathematical geometry/precision, not provider or
  allocation permission. Add layouts, formats and operations only for a real
  consumer. Compact rows/head batches are the first shared dense geometry.
- Model/source lowering stays authoritative. Cold numerical contract and
  backend capability determine the immutable executable choices and workspace
  admission. A native math contract is not the exact CPU reduction contract.
- Native adapters translate geometry and borrowed views into vendor calls;
  use monomorphized commands and existing actor/flight/lease ownership. No
  second stream, buffer cache, root publisher or backend-specific model loop.
  Backend-local read/write dependency and retirement semantics stay at that
  boundary. Unsupported geometry refuses before work; an actual failed native
  submission cannot retry with another implementation on the same root.
- Reuse mature native libraries for large dense/attention blocks. The next
  architectural boundary is native batched row-wise and attention regions
  (RMS, gating, QK/rotary and stateful attention), then graph/dispatch
  amortization over the existing invocation/cohort plan. Profile real model
  throughput before adding provider-specific specializations. Do not force
  dense, quantized, attention or stateful operators into one universal GEMM
  interface; compose the smallest shared contracts that actual consumers use.

Earlier execution priorities below retain context, not precedence over the
[ordered implementation plan](../FULL_IMPLEMENTATION_PLAN.md):

- fix CUDA fused identical-lane correctness before wider CUDA performance work;
- keep accepted HIP batching on the existing scheduler/cohort/state ownership; the
  direct recurrent-state cohort consumer lost its A/B on gfx1150 and is removed while
  its reusable row-aware kernels remain dormant;
- keep `4070610`, `c5b3fad` and `ffd5ff8` as the current gfx1150 HIP path. After
  residency, decode is no longer projection-dominated: projection~33.5%, RMS~29.2%,
  GDN~21.5%, QK/rotary~9%. `ffd5ff8` fuses residual materialization into RMS squares
  and improves C4/decode-heavy wall time ~1.1% while retaining the standalone residual
  primitive. Broader RMS scalar-cascade and fused-vector-tail candidates both reduce
  launches substantially but lose decode-heavy wall time, so their reusable primitives
  remain dormant. Current `a5c57c` selects the plane32 cached-GDN Q/K normalizer. Transient
  HIP device events now show projection owns~60–62% of steady decode device time and its
  exact GEMM body owns~92.9% of projection time. `072b791` retains an exact wave32
  projection sibling but gfx1150 selection loses device and wall time. `253a565` retains
  exact rows2 input reuse, but the dominant3584x1024 shape flips sign between repeats,
  contraction/head lose and other expansion gains are only~3%, so rows1 stays selected.
  `55477b4` retains exact adjacent-lane packed-word sharing, but gfx1150 loses ~2x.
  `ba8c5ea` retains exact input-certified packing/GEMM composition;3584x1024 is flat
  (~0.6% faster) while6144x1024 regresses~19.7%, so canonical input checks stay selected.
  Production source/resident authentication proves byte identity/coverage, not BF16
  finiteness; retain both exponent checks. `d717c7b` adds exact packed-index hoisting.
  On A1 gfx1150 the resident full-K64 hoisted traversal wins direct timing and the
  47+16 real-model A/B (~10.2% lower warm request latency). Select it at cold preparation
  initially for the qualified gfx1150 resident HIP policy; the later gfx1151
  selection uses the same primitive. Device-event re-profile on A1: projection19.48ms (~52%),
  RMS7.35ms (~20%), GDN6.73ms (~18%) of37.27ms/cached token; next individual
  non-projection kernel is GDN key_reduce3.10ms/token. `7d0b395b` retains exact
  parallel8x16 subtotals; direct kernel time improves25–28%, but real0.8B 47+16
  mean request improvement is only~0.75% with overlapping ranges, so keep
  scalar selected and parallel reusable. RMS scalar review gives no clear
  next cut. `6f2ededf` retains exact two-barrier projection subtrees with
  unchanged math/status; direct A1 timing is flat (<=1.5% gain), so the
  current four-barrier hoisted consumer stays selected. X2 runtime recovery and
  native lifecycle are complete (`42d4703d`); all three real model catalogues
  consume ~168MB incremental physical VRAM. `38f20ca3` qualifies gfx1151
  resident native accounting (1GiB opaque + unchanged 1GiB code bound).
  X2 physical localization shows independent prefill dominates C8 short-wave
  cost (1,589.56ms versus87.68ms/cached cohort step); GEMM680.35ms and GDN
  triangular262.65ms are the leading individual kernels. `f7ebf647` retains
  exact request-tiled weight sharing, but tile2/4 loses direct timing.
  Existing hoisted traversal wins all12 direct shapes; `99eb7990` selects it
  for qualified resident gfx1151 too, after exact real0.8B/2B ABBA at C1/C4/C8
  improves latency7.75–13.83%. No extra selection machinery. See CURRENT_BASELINE.
  `4a5961da` selects exact guarded GDN triangular on qualified gfx1151:
  reusable separately rounded FP32 multiply-then-add, exact zero handling
  and widened fallback; original sequential solve/reduction unchanged.
  Direct timing improves46.8–63.1%; actual0.8B/2B C1/C4/C8 ABBA improves
  all means4.74–10.95%, exact outputs/replay/lane invariance and unchanged
  dispatches/ownership. `2ed9c10f` / `282a3437` extend actual HIP shared
  prefill composition using the existing cohort and independent state roots.
  `fd914f63` selects resident128-token tiles to recover untiled C8 locality;
  C4/C8 means fall3.5–6.9% versus the previous checkpoint, exact outputs.
  Distinct-prompt complete state/logit and public state-only cohort checks
  pass. Next localize the shared path and target measured remaining private
  stateful work or projection throughput. Fresh paired vLLM remains blocked
  by missing pinned provider closure.
  Combined backend feature boundaries restored at `c89d0ee7`; full gate now
  stops at a separate CPU cache admission assertion. See serving plan;
- optimize L5 27B streamed source/transfer overlap as a distinct memory-constrained mode;
- benchmark completed changes quickly against the canonical current baseline, with no
  speculative test matrix or duplicate paging/COW/streaming abstraction.

L5 remains the only source-authoring host; X2 and A1 remain execution/testing only.
Exact L5 commits move by verified Git bundle; no push merely for transport. On23 Nov,
A1 Radeon890M/gfx1150 physically passes the public0.8B `run-rocm` path at signed
`6f4418b`, including default tokenizer-owned single-turn chat framing and clean KFD
retirement. Its local2B payload is incomplete, so do not perform a large transfer just
to extend that canary. A1 RTX4060/SM89 CUDA remains unqualified until the remaining
SM86-closed leaves are generalized and physically qualified. No push unless explicitly
requested.

Use the continuation queue below over historical milestone notes later in this file.

Provenance commit: `6d74f76`.
Scope: P02/P03/P08/P11–P14/P17; CPU truth before GPU specialization.
Contracts: [large immutable sources](../IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md),
[Qwen basics](../serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md),
[Gemma family](research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md).

## Uncommitted

### 6 Dec — exact projection dispatch reduction

- [x] Physical row-merge arithmetic screen on X2, both installed rocBLAS
  7.2.4 builds, real gate/up geometries with adversarial synthetic BF16 words:
  2B exact at every width 1–8 and roughly 20% lower pair time; 0.8B mismatches
  at every width despite identical kernel symbols within the geometry.
  [Results and limits](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-row-merge-arithmetic-screen-no-selection).
  Reject unconditional concatenation. Prove actual admitted full-K unstaggered
  traversal, tail, epilogue and selection constraints for each merge; then use
  one authenticated immutable parent and exact member views. Do not pin a
  solver by name or duplicate weights merely to force the candidate.
- [x] Paired output placement: exact reusable widening kernel, zero
  production consumers. 360 timed public requests matched; 2B C8 pooled
  +0.53%, 0.8B C8 -0.19%, so reject the consumer rather than extend
  qualification of a losing candidate. Retain original separate stock
  descriptors. [Comparison](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-paired-output-placement-validated-diagnostic).
- [x] Repair fresh-process SDK retirement expectations after 11ae77f7
  retained the compiler context. Exactly 2+8 GiB, two Scratch reservations,
  original backend owner, no fence and no model/tokenizer reader retained.
  Physical 2B profiler/0.8B ordinary SDK lifecycle passes; clean selected
  D8 counts 736/187 total/weight.
- [x] Screen output-channel-parallel full-K WMMA without changing BF16
  rounding. 24 original 2B matrices, all widths 1–8, 3,538,944 exact BF16
  comparisons, rotating twelve matrices per shape: 15–16% lower
  2048×2048 and 24% lower 6144×2048 event time. Retain pitched compact
  BF16 primitive in shared WMMA module, exact Rust physical guards and
  original widened/paired regressions pass. No consumer selected.
  [Details](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-full-k-small-tile-bf16-projection-screen).
- [x] Repair stale projection status-tree test for both actual reduction
  branches. X2 HIP units: 182 passed, 22 ignored.
- [ ] Complete assembled gate: L5 source passed, GPU phase timed out during
  dependency compilation; subsequent phases not reached.
- [x] Integrate and measure full-K through existing resident weight owners,
  original flight and cold catalogue; retain compact FFN rounding and use
  direct widened destination for other eligible native decode projections.
  2B C1/C8 +9.70%/+6.41% all-offered throughput, 736→676 pure D8 kernels,
  108/187 weight calls replaced. 360 exact timed requests across both
  models; actual 2B/0.8B ragged state/logit/packet/withheld controls and
  cross-binary reference digests match. Expanded operator screen
  2,359,296 comparisons with no finite mismatch/nonfinite status mismatch.
  [Integrated measurements](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-integrated-full-k-decode-candidate-selection-pending).
  Physical Rust packed/direct-widened regression passes, including
  strided output guards and sticky status. Retain implementation dormant;
  source/architecture gate passes.
- [x] Open the full-K cold capability for the inspected stock selection
  closure, not the SONAME. Actual library/catalogue/image identity and
  default source selection, operand mapping, full-K traversal and epilogue;
  no solver override, hot-path query, additional weights or new profile.
  Actual selected SDK 676 pure D8 executions, exact singleton state/logit
  and withheld controls plus C2/C4/C8 on both routes, tight 10769 MiB and
  other rocBLAS 7.2.4 build cleanly use stock (736 D8).
  [Selection and actual limits](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-qualified-cold-full-k-selection).
- [x] Complete previous assembled gate. Source/GPU and resumed CPU, SDK,
  cache, references, CPU product, serving, native protocol/UI and
  acquisition passed on 9ff56b97; portable-release/tooling passed on
  8f5daa08. All 13 phases then passed together on extended selection.
  Main pushed and verified 9ff56b97; no release published.
- [x] Screen full-K fused gate/up + exact table activation: 180 exact
  timed requests, 2B C8 +0.50%, D8 candidate 628 vs selected 676 actual
  executions; two-wave screen loses to four-wave. Reject default consumer;
  retain exact reusable four-wave primitive and physical differential
  without changing selected source/catalogue.
  [Measured comparison](evidence/PERFORMANCE_HISTORY.md#6-dec--x2-rocm-fused-full-k-gateup-and-activation-not-selected).
- [x] Extend qualified full-K on same stock closure to 16/4096×2048
  and 2048×6144. Direct widened FFN down; 554,400 exact screen words,
  exact 2B/0.8B singleton/cohort state, logits and withheld controls;
  360 exact ordinary timed requests. 2B C1/C8 +3.76%/+3.72% pooled,
  actual D8 676→610, 79→13 stock calls. Tight 10769 MiB remains stock.
  Assembled 13-phase gate passes. Reject 512×2048 substitution
  (stagger mismatch) and current WMMA output-head tiling (2.46×
  slower at D8), keep stock. [Measured baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-extend-qualified-full-k-projection-coverage).
- [x] Select K128 vectorized contiguous 248320×2048 output head
  on same inspected stock closure. 35,758,080 exact finite/category/status
  comparisons, actual Rust physical guards and 2B/0.8B state/logit
  continuations pass. 360 exact timed requests, 2B C1/C8 +6.47%/+5.02%
  pooled, later D8 610→609, stock 13→12, head busy 9.1–9.3→6.8–7.2 ms.
  Tight 10769 MiB stock fallback, all 13 workspace phases passed.
  [Measured baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-select-vectorized-full-k-output-head).
- [x] Screen packed attention RMS/rotary/gate extraction and explicit
  member trig. Physical exact differential, 360 exact public timed
  requests; D8 candidate 609→567, C8 2B +0.27% / 0.8B -1.60%.
  Reject consumer, retain reusable kernels and test with no catalogue.
- [x] Screen complete-head GDN recurrence + RMS/gate. Exact next-state
  and output words, D8 register-retaining 303.382 vs 91.317 µs staged;
  simpler reread 101.597 vs 80.368 µs staged. Keep reread primitive
  unselected; avoid collapsing tiles into occupancy-limited head blocks.
  [Measured results](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-larger-attention-and-gdn-regions-not-selected).
- [x] Screen exact staggered K/V traversal and integrate independent
  paired K128 widened outputs. 12 variants ×258,048 finite/category
  comparisons; actual original 12 matrices, all widths1–8, exact Rust
  rotated-reference guards. D8 stock pair82.918→8.506 µs event time.
  All360 exact serving requests; 2B C8 +0.84%, C1 median +1.31%
  (pooled gain affected by control outlier), unchanged0.8B within0.3%.
  All13 assembled phases pass on candidate.
  [Measured results](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-exact-staggered-kv-pair-selection-pending).
- [x] Select the qualified staggered pair. X2 real host fit recovered
  without overrides. Original 2B/0.8B singleton and C2/C4/C8 state,
  logits, packet and withheld/replay digests match exactly. Finite
  control/candidate/tight profiles each deliver 72 tokens, nine fused
  batches and clean retirement. Four steady D8 steps each: 609→591,
  12→0 stock weight calls; tight 10769 MiB stays stock at 736.
  Reuse the prior matched serving comparison; no additional fixture.
  [Selected baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-select-qualified-staggered-kv).
- [x] Native cached GDN: exact ordered FP32 recurrence, uniform private
  pointer choice, 1/2/4/8 cohorts with one recurrence launch each.
  Reusable LDS/register tile choices, original CubeCL reference and
  shared raw HIP launch checks. Qualified D8 event time 58.184→30.069 µs;
  eight physical tests and original 2B/0.8B full-state/logit/withheld
  digests pass. 360 exact matched requests: 2B C1/C8 +0.95%/+2.13%,
  0.8B +1.00%/+2.96%, all 13 workspace phases pass.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-native-cached-gdn-recurrence).
- [x] Select vectorized full-K projection tiles: nine compile-time variants
  exact on 54 rotating original matrices. K64/two-wave medium and
  K128/four-wave tiny/head use existing owners and K16 order. Physical
  packed/widened guards, both real-source full-state/withheld digests,
  all 360 matched native requests and 13 workspace phases pass.
  2B C1/C8 +1.74%/+2.76%; unchanged 0.8B within 0.7%. Finite native
  trace still 591 D8 executions/181 native weight launches/zero stock.
  Fresh optimized vLLM ordinary 2B C1/C8 49.180/235.951 tok/s.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-vectorized-full-k-projection-tiles).
- [x] Compact prefill FFN, selected terminal full-K projection, private GDN
  gather and direct state epilogue; reuse scratch-sized independent sigmoid
  calls. Both real models' aligned 2/4/8 full-state/packet/logit/withheld
  digests, physical transport, 680 matched requests, all 13 gates and
  normal/tight SDK replay pass. P8 actual executions 2677→2082, D8 still
  591; 2B/0.8B C8 first-token TTFT −6.30%/−4.72%. Fresh vLLM trace:
  C8 47+1 1334 kernels, steady D8 389. Instrumented native span increased;
  ordinary delivered gains are the acceptance result.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-compact-prefill-regions-and-private-gdn-states).
- [x] Exact native ordered QKV/direct RMS and grouped bounded Gram.
  Reuse the cached GDN FP32 primitives and ordered row folds, with
  original residual RMS selected (native residual doubles P8 time).
  Initial candidate: 1040 exact requests, full-state witnesses on both
  models, normal/tight SDK, four physical differentials and 13 gates.
  Refined selector passes affected source/GPU gates.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-exact-ordered-qkv-and-direct-rms).
- [x] Shared prompt/committed gathers, prefill member Conv4, adjacent
  projection pack reuse and independent vectorized sibling workgroups.
  Original exact state/packet/logit/withheld witnesses on both models,
  680 matched requests, physical differentials and normal/tight SDK pass.
  P8 2082→1564, D8 591→507, native weight calls181→121; 2B C8 +1/+16
  +3.85%/+1.41%, 0.8B C8 +16 +4.16%.
  Workspace gate 13/13; CPU scheduler retry passed unchanged.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-shared-gathers-and-independent-projection-grids).
- [x] Acquisition, portable-release and tooling gate phases passed
  on 3041e585; previous checkpoint's 13-phase gate complete.
- [x] Shared native ordered QK/rotary with aligned span reuse and
  private ragged positions; generalized member append and bounded
  multirow score/value grids. Three physical differentials, both
  models' state/packet/logit/withheld witnesses, 1000 exact serving
  requests, normal/tight SDK, all 13 gates. P8 1564→1174
  (below prior vLLM1334); D8 507→465 (prior vLLM389).
  2B C8 +1/+16 +2.47%/+0.52%; 0.8B combined C8 +1 −1.60%
  pooled with lower median TTFT, sustained +0.09%. Retain all waves.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-shared-rotary-and-private-member-attention).
- [x] Packed normalization/projection edges, exact gated GDN RMS
  epilogue, one-use adjacency on the original scratch. D8 465→380
  actual executions, P8 unchanged1174; below prior vLLM389/1334.
  Both models' complete state/packet/logit/withheld witnesses,
  physical differentials, 1000 exact timed requests, normal/tight SDK
  and all 13 gates pass. 2B/0.8B sustained C8 +0.12%/+0.45%;
  0.8B combined first-token −1.42% pooled, median TTFT slightly lower.
  Execution-count milestone achieved; throughput/latency parity open.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-packed-normalization-and-gated-projection-edges).
- [x] Non-temporal K64 medium full-K projection operands; original
  pitches and independent paired accumulations. Screen12 variants on55
  authenticated original matrices, all exact; retain two-tile/inactive
  replication alternatives unselected. Packed gate/up device aggregate
  7.713/7.545→6.047/6.028 ms; unchanged380 D8/1174 P8. Both models'
  exact state/packet/logit/withheld witnesses, physical guards,860
  matched requests, normal/tight SDK and13 gates pass. Sustained paired
  comparisons favor candidate, but substantial shared-host timing drift
  prevents causal pooled gain attribution.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-non-temporal-full-k-projection-operands).
- [x] Fresh original2B native/vLLM/native comparison on a127cef6:
  C1 38.377/49.451, C8 214.679/235.737 tok/s,255 exact requests.
  Pitched tied head selected with128 B row padding and non-temporal
  K128, original authenticated owner and explicit placed-row views.
  Device screen6.931/7.112→4.756/4.812 ms D1/D8; integrated matched
  pair C1 38.400→42.541, C8 214.915→226.096 (+10.8%/+5.2%).
  Both models' full state/packet/logits, normal/tight SDK and340
  exact timed requests pass. Initial contiguous-view refusal fixed.
  All13 phases across initial/fixed source; final strict CLI Clippy
  passes. Exact final full feature-boundary rerun pending.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-matched-optimized-comparator-and-pitched-tied-head).
- [x] Complete final source/GPU feature-boundary gate on75827004
  after the placed-view correction; all13 phases now complete.
- [x] Ordered paired FP32 Gram/prior products and single core/state
  tiles, preserving cyclic stock SGEMM FMA order and independently
  verified FP32 provider closure. Exact screen across16..384 heads;
  selected bounded16..256 pairs and32..256 singles. Physical P8
  1174→1138, FP32 product180→144 and10.58→8.77 ms; D8 unchanged380.
  Both original models' state/packet/logits,340 exact timed requests,
  normal/tight SDK and retirement pass. 2B C8 +1 TTFT139→126 ms
  in one matched pair; sustained232.65 tok/s, timing variation retained.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-ordered-paired-fp32-prefill-products).
- [x] Complete portable-release and tooling on4ea53319; all13 gates.
- [x] Expand existing vectorized BF16 and cyclic sibling projection
  selection for narrow and short prefill, exact stock selection
  transition at192 rows for512×2048. Original-weight screen and
  exhaustive2112 invocations, both models' exact state/packet/logits,
  680 exact matched requests, normal/tight SDK, all13 gates pass.
  Physical2B P8 1138→1066, D8 unchanged380; sustained2B C8
  233.755 tok/s, 0.8B C1/C8 +8.31%/+5.68%; first-token rates
  slightly positive. Cooperative tile screen slower on most large
  shapes, not selected; experimental body retained run-local.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-narrow-and-short-prefill-bf16-projections).
- [x] Batch checked private-root clears on the original scoped actor,
  claiming all initializing Writes and retaining the original completion
  owner before submission. No scheduler delay or admission relaxation.
  Both models' exact state witnesses, zero/tail state, withheld work,
  normal/tight SDK and 720 exact matched requests pass. First-token
  TTFT 2B C8 126.0→99.3 ms, 0.8B C8 101.4→71.3 ms;
  singleton 44.5→40.4/27.5→24.2 ms. Median sustained C1/C8 gains,
  but pooled 2B C8/0.8B C1 regress with slow waves retained.
  Physical P8/D8 model counts unchanged1066/380; 384 fresh-root H2D
  copies replaced by device fills per timed C8 wave.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--x2-rocm-batched-private-root-device-clear).
- [x] Complete the five remaining workspace phases for 68161faa:
  native-protocol, native-ui, acquisition, portable-release, tooling.
  All13 phases passed on the unchanged implementation.
- [x] Fresh original2B native/optimized-vLLM/native comparison on
  68161faa: C1 42.467/48.746, C8 231.114/233.078 tok/s, 255 exact
  timed requests, all three servers retired. C8 TTFT97.332/103.312 ms.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--x2-rocm-refreshed-optimized-vllm-comparison).
- [x] Screen stock BF16 alternatives for large prefill: 900 configurations,
  316 exact,52/52 exact follow-up. Local exact unstaggered selector
  reduces isolated N376 time by10.9%/13.9% on square/down products;
  360 exact timed2B ABBA requests, C8 sustained221.836→206.491
  tok/s (−6.92%). Not selected; all three source edits removed.
  Underlying shared alternative recovered in the 9 Dec preservation audit.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--x2-rocm-large-stock-bf16-solution-screen-not-selected).
- [x] Repeat root-clear sustained timing guard: matched ABBA,180 exact
  timed requests, eight clean retirements. 2B C8 206.087→213.178,
  0.8B C1 58.810→58.994 tok/s; TTFT −21.9%/−18.9%. Neither prior
  pooled regression reproduced; keep timing variation and selected clear.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--x2-rocm-root-clear-sustained-timing-recheck).
- [x] Profile accepted 2B singleton decode; weight projections dominate
  ~18.2/20.5 ms of kernel busy time. Share existing compact FFN and
  packed RMS/GDN lowering with native singleton decode, keep prefill
  and observer paths. No new allocations or kernel variants. Physical
  warmed singleton gather-to-argmax488→379, pack115→24; both models'
  exact state/packet/logit witnesses, normal/tight SDK, 900 exact timed
  requests and twelve clean retirements; all13 workspace gates pass.
  Sustained C1 pooled +0.75%/+1.38% (0.8B/2B), lower delivered ITL;
  0.8B C8 guard mixed, combined −1.67%, no causal C8 gain asserted.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--x2-rocm-shared-packed-singleton-decode).
- [x] Refresh optimized vLLM after shared singleton lowering:
  4f94596f native/vLLM/native, 255 exact requests, three clean retirements.
  2B C1 43.079/48.879, C8 231.492/234.209 tok/s; C8 TTFT/ITL
  97.798/29.256 versus101.823/30.139 ms.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--x2-rocm-refreshed-comparator-after-singleton-lowering).
- [x] Extend qualified full-K projection to original 27B decode:
  80 stock cells/560 alternatives/224 exact; reusable vectorized cyclic
  traversal preserves original BBS TN reduction, no extra backing/padding.
  Matched native pair90 exact timed requests, C1/C8 pooled
  3.0986→3.3306/10.6325→11.1698 tok/s (+7.49%/+5.05%);
  four cross-binary full-state/logit witnesses exact, all13 gates,
  2B/0.8B serving smoke36 exact including warm, clean GPU retirement.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--x2-rocm-cyclic-full-k-27b-decode).
- [x] Refresh optimized 27B comparator on ca291428: 255 exact timed
  requests, native/vLLM/native, three clean retirements. C1 3.326/3.799,
  C8 11.164/13.316 tok/s; TTFT381/299 and1546/1246 ms, same75GiB.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--x2-rocm-refreshed-optimized-27b-comparison).
- [x] Screen weight reuse across independent activation tiles:
  80 cells/1360 alternatives/728 exact; production-body59 boundary
  cases exact. Broad two-tile prefill ABBA720 exact timed requests;
  C1 TTFT 40.017→38.885/23.859→21.305 ms (2B/0.8B), but pooled C8
  sustained −7.57%/−10.22%. Reject all production wiring, retain
  reusable compile-time primitive without consumers.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--x2-rocm-reuse-weight-fragments-across-activation-tiles).
- [x] Parallelize independent whole-shard authentication in shared
  ExtentSource: at most four scoped workers, original SHA/stamp/chunk
  checks and ordered header closure, atomic admitted scan/stack budget
  with serial fallback. Original27B ABBA,180 exact timed requests/four
  clean retirements: verified open60.547→22.744s, full readiness
  176.907→142.622s. All13 workspace gates and four prior exact
  27B state/logit witnesses (112 domains) pass. No steady-state gain asserted.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--shared-bounded-parallel-shard-authentication).
- [x] Resident upload: admitted wider 8MiB HIP direct windows, borrowed
  authenticated dense bytes, existing 1MiB fallback and original
  finite/coverage/physical completion guards. Original27B ABBA180
  exact timed requests, four clean retirements: ready140.219→107.275s,
  upload94.230→61.367s, windows52,934→6,864. Exact state/logit witnesses
  27B4/4, 2B10/10, 0.8B10/10; normal/tight SDK exact replay and joined
  retirement; all13 workspace phases pass on unchanged production diff.
  Ordinary physical matrix healthy/first/last unknown pass; corrected
  stale structured resource refusal assertion (control failed identically).
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--x2-rocm-wider-authenticated-resident-upload).
- [x] Shared bounded parallel extent verification: same staged bytes,
  independent SHA256, up to four scoped workers including caller,
  separately admitted stacks and serial tight/small fallback.
  Original27B ABBA readiness101.258→95.885s, upload57.329→51.911s,
  SHA26.141→16.021s; IO15.034→15.313s. All180 exact timed requests,
  four clean retirements. Initial pooled C8 regression included
  two slow waves; separate BA320-request guard11.224→11.236 tok/s,
  no repeated regression. Exact27B4/4,2B10/10,0.8B10/10, both SDK
  profiles, large-read integrity/admission test and all13 workspace
  phases pass; unchanged GPU upload-owner evidence reused.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--shared-bounded-parallel-extent-verification).
- [x] Screen larger resident windows and attribute other cold prep.
  24MiB refused by original32MiB copy/bounce workspace cap;16MiB
  within cap lost both ABBA pairs (180 exact timed requests):
  windows6,864→3,584, authenticated bytes60.87→57.43GB,
  staging4.425→10.716s, upload52.602→58.662s,
  readiness97.002→102.639s. At that checkpoint remove both temporary
  policies:16MiB measured loss,24MiB policy-blocked/unmeasured (later
  reopened and selected below).
  Native catalogue compile20.300s of22.141s residual; diagnostic
  106 modules,18.680s HIPRTC,1.414s define/transpile,0.230s load,
  93 distinct generated-source hashes and13 repeated occurrences
  costing3.152s RTC. Prior accepted source/ownership/SDK gates
  unchanged; diagnostic exact outputs and clean retirement.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--resident-window-sizing-rejected-cold-catalogue-attribution).
- [x] Exact-source bounded native catalogue code reuse. Original
  resident C++ actor, temporary admitted16MiB within existing
  non-overlapping initialization allowance; exact source equality,
  independent module inventory/load/IO metadata; no new compiler
  instance, persistent executable cache or source/math policy.
  27B ABBA106 modules, RTC106→93, catalogue20.229→17.191s,
  readiness96.505→92.857s,180 exact timed requests and four clean
  retirements, C1/C8 steady metrics essentially unchanged. Focused
  bounded retention unit, all13 workspace phases, exact27B4/4,
  2B10/10,0.8B10/10 and both SDK profiles pass; original unknown
  load/retirement mechanism unchanged (no new physical injection).
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--bounded-exact-source-hip-catalogue-code-reuse).
- [x] Reopen larger windows at user direction: separate bulk source
  read/copy allowance from ordinary32MiB limits; admit actual original
  host bytes through128MiB logical (136MiB rounded,256MiB copy/bounce).
  Real 8/16/24/32/64/128 sweep all complete;24MiB91.225s vs
  8MiB93.766s;64/128 slower with old packing. No global host/device
  limit increase. All13 bulk primitive workspace phases and integrity
  test pass, all actual serving outputs exact. Retain8MiB default.
- [x] Select combined24MiB+single-pass direct packing: matched27B ABBA,
  ready93.627→82.082s (-12.33%), upload52.591→41.384s (-21.31%),
  windows6,864→2,668, staged payload initialized once with exact padding
  and no redundant alignment copy. All180 timed requests exact, four
  clean retirements, steady C1/C8 essentially unchanged. Preferred24MiB
  with8/1 fallback; no global cap increase. Source/GPU phases pass.
  Exact uninstrumented27B4/4,2B10/10,0.8B10/10 and both SDK
  memory profiles pass with joined retirement. Other11 workspace phases
  not rerun (all13 on bulk precursor); no new physical fault injection.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--single-pass-24mib-resident-upload-and-historical-limit-audit).
- [x] Historical refusal/limit audit: correct the 24MiB classification;
  distinguish policy-blocked, incomplete, deadline miss, measured scoped
  loss/neutral/inconclusive, correctness/ownership failure and selection.
  Review four owning plans, relevant history/baseline and source guards.
  [Audit and opportunities](evidence/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md).
### 8 Dec — host-prioritized performance revisit queue

User order: pvl-x2 first, hardware-gated work deferred. All open
opportunities in the [audit](evidence/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
remain tracked here; historical superseded failures do not require reruns.
Advance in the following order, skipping only a genuinely blocked cell
rather than holding unrelated work. A first-stage fit refusal is not a
performance result. Classify it, inspect the policy, and either fix the
admitted design or record the exact resume condition. No new hardware,
weights, trust or device-configuration changes implied.

**X2 first — existing hardware and cached source; contained screens**

- [x] X2-01 — Authentication worker scaling1/2/4/8/16/32 complete.
  Real27B24MiB bookend and repeated best: readiness82.483→59.656s,
  verified open21.970→10.175s, staged SHA11.158→3.745s. 32 requested
  uses18 independent shard workers and24/25 large-window hash
  workers; actual128MiB span screen exercises all32, 36.0GB/s vs
  4-worker6.69GB/s. All72 timed serving requests exact, eight clean
  retirements. Select shared32 ceiling/1MiB work grain; actual CPU,
  geometry and admitted buffer/stack fallback retained. No universal
  saturation claim or new pool. Focused source/cache pass, exact
  physical27B4/4 (passive RTC capture),2B10/10,0.8B10/10, normal
  and tight SDK replay/retirement pass; remaining11 phases not rerun. [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--scale-independent-authentication-through-32-workers).
- [x] X2-02 — Exact-source reuse13/106, independent native compiler
  workers selected on qualified Linux gfx1151 resident text policy.
  Original93 distinct sources/code objects;1–32 in-process callers
  serialize,16 independent processes lead actual cost/fit (1.784s
  compiler-only vs15.396s serial). Native bounded16x480MiB RLIMIT_AS
  +512MiB parent within original8GiB; actual host admission, loaded
  library identity, exact target/options, bounded private IPC, joined
  child retirement; original actor owns all106 modules. Btrfs maps/stat
  mismatch resolved in2d778927; not a performance refusal.
  Final matched27B ABBA ready60.904→45.986s (-24.49%),
  catalogue17.320→3.139s (-81.88%), RTC15.687→1.739s. Same
  physical inventory,180 timed exact requests, four clean retirements,
  steady C1/C8 unchanged. Exact actual CLI source corpus recompiled
  on opposite routes93/93 each; varying fresh-process names are
  shared-memory slice identifier permutations, not normalized for
  production or acceptance. Actual one child killed after handshake,
  all16 joined before serial fallback, nine timed exact requests
  and clean retirement. All13 final workspace phases pass; actual
  27B4/4,2B10/10,0.8B10/10 state and normal/tight SDK replay exact
  with16 workers. Default CLI registers held ELF, SDK opt-in explicit;
  serial fallback preserved. No new physical unknown wait injection,
  cache, dependency or budget change. [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--select-native-hiprtc-compiler-workers).
- [x] X2-03 — Select standalone HIP max-width2 and active2/3.
  Auto2 at active2/3; exact [2,1] scheduler, native greedy arena and
  width-dependent catalogue sized from admitted width, independent
  roots2*active+2. CUDA0/4/8 unchanged. Actual native0.8B/2B/27B
  max2 state/logit/packet/withheld witnesses exact vs wider controls;
  27B B4 regression passes. Public2B active2/3 sequential vs B2,
  offered1/2/3/6 (including refill), plus existing4/4 control:
  120 timed/180 incl warm exact requests, no admission refusal or
  hidden larger width. C2 ~36→70tok/s, C1 unchanged; active3 odd
  survivor work can reduce even offered6 throughput vs active2,
  revisit X2-09. Actual2B model upper6,621,894,096→6,418,135,656B
  active4→2, roots10→6;27B active4→3 saves489.7MiB. CLI auto2/3
  exact17 requests with actual fused_cohort wire observation and
  health widths[2,1]; fix comparator field/self-test. Reference HIP
  0.8B active2 width0/2 exact replay (18 requests). All owners joined,
  all13 workspace phases pass. No new physical fence fault injection.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--standalone-hip-two-member-cohorts-and-active23).
- [x] X2-04 — Actual rocBLAS provider scratch and planned geometry
  capacity. 1,400 query cells (current original inventory and wider
  dimensions): all sampled BF16/pair/FP32 products and inversions0
  extra bytes; order64/128RHS,384 independent matrices direct24MiB,
  factor12MiB; 1536 direct96/factor48,3072 direct192/factor96.
  Parameterize attached provider/actual scratch view, exact cold
  table capacity from planned geometries with source host lease;
  current64MiB model default unchanged, no global cap increase.
  Physical64/128/256/64 bookends: all executed direct/factored
  cells exact, short views refused;14/16 prepared entries beyond
  old8 limit. 3072 batch factor+two solves6.875ms vs direct59.876ms
  at256MiB, no established gain from more scratch once fit.
  Final128MiB repeat exact, invalid cold config refused without fence.
  All10 state digests per0.8B/2B/27B exact,51 SDK requests exact
  incl actual width8 normal/tight;13 workspace phases and final
  affected source/GPU rerun pass. No new unknown-completion fault.
  Order128 single-panel physically exact (factor96MiB at1536);
  >128 needs different packed-panel implementation, not just bytes.
  Larger widths/regions remain X2-06/07; current32MiB smaller scratch
  is a possible untested whole-model candidate, not a rejected one.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--actual-rocblas-scratch-requirements-and-planned-geometry-capacity).
- [x] X2-05 — Revisit shared resident transfer economics (core screen complete).
  - [x] a6cbc26f: packed portable finite BF16 validation and dense/no-pad
    scoped direct eligibility. Matched27B46.485→41.740s (-10.21%);
    tight2B13.164→9.150s (-30.49%), actual zero-padding24MiB direct.
    All144 matched warm/measured requests exact,30 state/logit witnesses
    cross-binary exact, normal/tight SDK replay and physical retirement;
    affected source/GPU and encoding checks pass. 24/8/1MiB unchanged.
    [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--packed-finite-bf16-validation-and-dense-direct-resident-upload).
  - [x] Completed bulk staging and authenticated adjacent-boundary
    reuse: current27B matched42.737→41.354s,72 exact requests,
    all four clean retirements. Physical27B profile:1,809 actual
    allocations/extents reused, read56.467→54.676GB,
    upload27.528→26.026s, allocation/admission1.217→0.446s.
    Exact source/matrix, capacity and original charge, physical barrier
    and Arc uniqueness, descriptor stamp before/after; changed stamps
    reauthenticate, Windows rereads. 40 source tests,30 candidate
    state/logit witnesses and10 same-binary27B control exact, normal/tight
    SDK replay and joined retirement. No new unknown injection.
    [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--recycle-completed-resident-source-staging).
  - [x] 25817315: complete remaining final workspace phases on the
    unchanged signed staging implementation: native-protocol, native-ui,
    acquisition, portable-release and tooling pass; all13 complete.
  - [x] Load-scoped source and pitched packing reuse + restored small
    cache eligibility measured on original27B ABBA/BAAB. Pooled
    42.099→42.478s (+0.90%), order-sensitive; not selected.
    All144 requests exact; 2,421 actual source allocation reuses,
    2,279 retained1MiB boundaries, 2,461/2,464 pack allocations
    recycled; cache restored101 read groups. All30 state witnesses
    exact, normal/tight SDK pass. Keep reusable optional UploadScratch
    and same-issuer source allocation API, ordinary model None uses
    accepted per-matrix transport. Combined8 phases and final affected
    source/gpu/sdk/cache/tooling pass; final default27B smoke41.863s
    exact, explicit Some2B10 witnesses/tight SDK exact. Full baseline
    13 phases retained; no complete new all13 gate on dormant interface.
    Individual source-only/pack-only/cache-only effects not independently
    timed; revisit with new consumer.
    [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--load-scoped-source-and-pitched-packing-reuse-not-selected).
  - [x] Bounded independently admitted host prefetch selected:
    initial27B ABBA41.356→38.850s; final fallback-hardened BAAB
    40.983→39.982s (-2.44%), three of four order pairs favor candidate.
    Actual27B2,170/2,170 overlapping copy intervals (3.561s),
    2,073 HIP API intersections (2.755s); no independent DMA claim.
    One joined worker, two independently admitted buffers, additional
    97.016MiB cold envelope at24MiB, exact coverage/finite/authentication
    and physical barrier/quarantine unchanged. Actual pressure refusal
    joins then retries serially, focused dropped-flight/stack test passes.
    All144 requests and30 state witnesses exact; normal/tight SDK pass,
    tight zero-padding40 actual flights, clean retirement. Initial affected
    source/gpu/sdk/cache/tooling and final source/gpu pass, not new full13.
    [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--bounded-resident-host-preparation-overlap).
  - [x] Physical pipeline window screen24/16/32/64/128/24MiB:
    readiness39.980/39.860/45.108/52.879/59.384s (24 median),
    all exact requested geometry including128 under original16GiB
    host limit; actual wider-window losses, not refusals.108 exact
    requests and six retirements. Counterbalanced16/24 and borrowed
    boundary comparison: unchanged39.853/39.856s, borrowed40.603/39.351s.
    Select24/8/1MiB unchanged plus actual adjacent boundary reuse
    (1,784 extents,1,870,659,584B skipped read/hash at24MiB).
    Two independently charged owners, same issuer/shard/adjacency
    and descriptor stamp before/after; host worker releases predecessor
    before returning next owner, actual GPU barrier before reuse.
    All144 diagnostic and72 final uninstrumented requests exact;
    raw final ABBA46.650→39.353s with anomalous slow final control,
    no stable15.6% claim. Source/gpu/cache/sdk/tooling,40 source
    tests, joined worker test,30 original state witnesses, normal/tight
    SDK and clean retirement pass. Prior full13 gate retained.
    [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--physical-prefetch-window-size-screen-and-adjacent-boundary-reuse).

**Transfer follow-ups — not gating X2-06**

- [ ] 8MiB+packing missing individual ablation remains untested, not
  refused or a measured loss. Consider with a causal new consumer or
  a tight host profile. Cross-matrix first-window overlap and discrete
  DMA/consumer timeline remain separate opportunities; repeat larger
  tiers only after a relevant mechanism/device/fit change. Do not
  broaden current host policy or treat this X2 unified-memory screen
  as general PCIe-device economics.

**Serving benchmark policy — real workloads first (10 Dec)**

- [x] Historical rapid feedback introduced Micro32+8 and Short128+128,
  not historical47+3. Both at C1 and the actual active cohort under
  investigation; use the same prepared workload/greedy policy/fit
  across control and candidate. Compare TTFT, actual output counts,
  reported output tok/s and post-first-text generation latency.
  Refresh optimized vLLM comparisons at meaningful checkpoints.
  Native2B C1 initial Micro/Short achieved75.98%/75.03% of vLLM
  reported throughput; do not claim general parity from older tiny
  prompts. Natural EOS and relaxed reported-work comparison retained.
  This historical rapid-feedback policy is superseded for performance
  selection by the real-workload policy below. No GPU benchmark in routine checks.

- [x] Optional matched workload tooling: Micro32+8, Short128+128,
  Everyday1024+128, Standard2048+256, Long16384+256 (input targets
  include original framing; output natural EOS/cap). Preserve47+3
  historical correctness/dispatch evidence. Frozen natural-text corpus,
  original local tokenizer, distinct warmup, same rendered completion
  bytes/greedy policy, cache policy recorded. Exact mode unchanged;
  realistic reported-work summary flags large output-length divergences
  without requiring identical generated text. Explicit optional matrix
  cells, no compulsory concurrency campaign or routine GPU workload.
  [Usage](../../../tools/serve-workloads/README.md).
- [x] Initial original2B C1 native/vLLM/native realistic profile
  smoke on X2, actual context18432, all15 measured and15 warmup
  requests complete, matching input counts, clean retirement.
  16,386 input/121 vs142 output: median TTFT52.702 vs5.380s;
  1K0.898 vs0.167s,2K2.062 vs0.396s. Standard output-length
  divergence flagged, ratio withheld; raw metrics retained. Optional
  closed-loop varied JSON workloads avoid artificial C1 queue delay.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#8-dec--initial-realistic-serving-profiles).
- [x] Initial corrected original2B C1/C32 Micro/Short ABBA against
  pinned optimized vLLM (context512); all280 requests complete.
  Relative output throughput Micro C1 90.68%, Short C1 85.10%,
  Micro C32 46.61%; Short C32 raw328.01/540.86tok/s, ratio withheld
  for five length-divergent request IDs. Actual Micro C32 only four
  C32 commits per run, mixed smaller cohorts also observed.
  [Baseline](evidence/PERFORMANCE_HISTORY.md#x2-06--corrected-matched-2b-serving-and-packed-gdn-lane-economics).
- [x] 10 Dec user decision: prioritize Everyday/Standard, Extended8K,
  Long16K and larger source-valid admitted contexts. Micro/Short remain
  rapid diagnostics and guardrails; modest costs are acceptable for
  repeatable realistic gains or a clean qualified longer-context
  foundation. No arbitrary threshold or universal no-regression rule.
  Default preparation Everyday/Standard; new Extended8192+256 profile.
  Actual original2B offline generation passes all six profiles, eight
  distinct measured prompts and warmup each; Extended8177..8251/cap256,
  five historical workload/warmup files byte-identical.
  Source math, state/ownership, admission and completion unchanged.
  [Durable rule](../../../AGENTS.md),
  [workload policy](../../../tools/serve-workloads/README.md).
- [x] 11 Dec benchmark naming/output policy: numeric input:cap labels.
  Short32:8,128:128; Medium1024/2048/8192 crossed with128/256;
  Long16384:256,30720:512,30720:1024; Extended61440:1024 and
  61440:16384. Exact numeric rendered targets avoid nominal32K/64K
  ambiguity. Portable hyphenated file stems/IDs; old CLI aliases.
  Medium-shared-256-v1 uses identical rendered prompts across caps,
  common tasks and nested excerpts across input sizes. Actual original
  tokenizer verified all13 profiles, eight distinct lanes plus warmup,
  every medium cap pair byte-identical and all9 excerpt triples
  nested. New1K/2K prompt bytes differ from old populations; preserve
  those raw measurements as historical; 8K/256 and all non-medium
  existing prompt/warmup bytes unchanged in the8-request corpus.
  Prefer Medium fixed-input/variable-output and fixed-output/variable-
  input studies; Short TTFT/fixed cost may dominate. Actual output
  lengths matter; natural EOS, no forced padding/minimum generation.
  Retain same cap and prompt identities across providers; cap override
  gets its own report label. 32K/1K instead of2K output, both64K
  cases Extended.
  Text-only measurement bounds support16K output,512KiB prompts,
  3600s requests, original aggregate/SSE byte limits; existing
  provider-bound wire observations retain512/600s until qualified.
  Equal-output comparison: keep smaller actual output population
  unchanged; scale only longer post-first-text intervals by
  (smaller total - request count)/(larger total - request count).
  Preserve actual TTFT, dispatch offsets and client overhead.
  Serial windows subtract summed saved durations; one-wave
  concurrent windows subtract changed latest completion. Raw values
  and original per-request length guard remain; normalize estimates
  even when that guard fails, but never missing usage/source,
  incomplete requests, or unmodeled refill/open-loop schedules.
  Equal totals use both real arms; output distribution may differ.
  [Workload policy](../../../tools/serve-workloads/README.md).
- [ ] At relevant performance checkpoints extend matched current-native/
  optimized-vLLM comparisons on Medium and Long, plus Extended after
  qualified fit, at C1/actual target cohort. Short is rapid diagnosis.
  Select useful cells with same actual input/cap/fit and raw plus
  equal-output-normalized comparison; preserve measured vs estimated.
  No compulsory campaign. Retest older short-only decisions as linked
  in X2-07/08/09/12 and Conditional-01.

**11 Dec user-directed objective — all three original BF16 models ahead of optimized vLLM**

- [ ] Final serving acceptance: 0.8B,2B,27B, all13 numeric profiles
  at C1 and C8, then relevant admitted wider cohorts/refill. Beat
  optimized pinned vLLM per model/workload/concurrency, not an average.
  Target lower TTFT and post-first generation cost, higher matched
  equal-output throughput, and no hidden regression in physical
  ownership, numerical/source validity, fairness, liveness or fit.
  Distinguish actual measured work from one-arm normalization; use
  repeated balanced comparisons where needed, never declare a win on
  missing/timeout/refused cells or a difference inside measurement noise.
  Temporary scoped trade-offs and clean enabling prerequisites may
  land, but each losing cell remains on the queue until closed.
  Short is a diagnostic during optimization, not an exemption from
  final acceptance. No per-helper full cross-product requirement.
- [ ] Order of work from the current crossed baseline (runtime9de02c4e):
  1. X2-11 finite configured response lifetime first; recover native
     0.8B C8 16384:256 and2B C8 30720:512 against retained matching
     vLLM (complete). 30720:1024 C1 text-cap slice implemented
     and actual both small models exceed512 (full results below).
     Qualify remaining30720:1024 cohorts,61440:1024 and
     61440:16384, bounded wire/retention/admission.
     Complete 27B old missing comparator arms and measure its shared
     Medium family, larger cells only after genuine physical fit.
  2. X2-07 0.8B C8 prefill scaling: actual R64 contiguous route,
     8192:128 TTFT82.187s vs19.037s, identical1024 output. Compare
     device/host attribution with 2B R64, 0.8B C1 R128; inspect
     row/shape admission, packed paging and exact projection/GDN
     paths before selecting a change. Concrete source lead:
     load.rs `long_pages` currently requires geometry support for
     256-row singleton prefill even for C8 R64 paged storage.
     geometry.rs allows R256+ only on2B. Thus0.8B remains
     contiguous, not a measured paging-fit refusal. First attribute
     actual accepted0.8B C8 8192:128/256 kernel and host costs
     vs selected2B; check score/append shape and genuine bounded
     page-table/arena admission independently of region size.
     Screen exact R64 direct paging with real0.8B state/logits/
     continuation, page/terminal tails and original ownership;
     compare actual same-shape ordered calls and serving results
     before any automatic selection. Widen projection/GDN regions
     separately with source-specific exact arithmetic. Prior
     numerical failures are not permission to widen a constant.
     No blind forced wider tile or unmeasured paging claim.
  3. 27B C1/C8 real-model prefill and decode: distinct24Q/4KV,
     weight/residency envelope; recover comparator and fit baseline,
     then attribute actual dominant kernels/traffic and submission.
     Preserve CUDA27B correctness track independently.
  4. 2B remaining TTFT/Medium generation and Long attention:
     reprofile selected QK writer at8K/16K; investigate PV,
     projection, private preparation and flight gaps; protect
     30720:512 singleton generation advantage. X2-08 graph capture
     legality before replay; X2-09 shape-stable refill and output.
  5. Close residual Short/fixed-cost and generation gaps on all
     models, including prior measured-losing reusable primitives
     only where actual shape/context changes justify revisiting.
     Rebaseline all admitted cells and retain any blocked/missing
     scope explicitly; continue until every target is met.

**X2 next — larger implementation, or fit/semantic preflight**

- [x] X2-06 — True active/cohort16→32→64, starting 0.8B/2B, then
  27B with current exact weight/root/scratch inventory. Separate
  offered, queued, active, physical members and step-token budgets.
  Qualify each actual width; don't gate larger screens on smaller
  width *speed superiority*. Record non-fitting model/context/width
  cells separately, not as a rejected batching mechanism.
  2026-12-08/09 checkpoint: explicit V2 HIP C16/C32/C64 on original
  0.8B/2B/27B. Fixed the eight-position rotary ABI for wide ragged
  decode (eb59613d); all six small-model width cases independently
  replay bit-exact full/compact state and logits, original16GiB host
  domain and24GiB device envelope. 27B actual fit at85GiB/context512:
  C16/C32/C64 require64.35/71.57/84.67GiB model+context; all230
  measured Micro/Short requests complete with genuine physical widths
  and one C64 Short fallback refusal. Short aggregate25.31/40.95/45.66
  tok/s, p95 TTFT9.74/16.64/32.98s. Single screens, not matched medians.
  No automatic width change (<=8). Corrected2B C1/C32 matched ABBA
  and actual27B dispatch attribution complete; see CURRENT_BASELINE.
  C64 Micro prefill70231 vs C32 3111:
  actual per-lane GDN fallback under full-root/mandatory workspace
  bound, both decode1589 dispatches/step. At86GiB still full arena
  unavailable; candidate power-of-two smaller GDN tile cuts C64
  Micro total81898→18730 dispatches, but35.743→35.574tok/s.
  Short440189 unchanged,44.161→44.109tok/s; tile path unexercised
  on its actual row/fit shapes. All130 paired outputs exact.
  Not selected, owned patch retained for causal scratch/prefill work,
  not a blanket loss across other geometries. Independent tiled state
  witness unexecuted. Original27B independent ragged/aligned replay
  C16/C32/C64 all exact (84.40/131.37/235.38s), clean retirement
  under85GiB/16GiB device/host budgets. All nine model/width decode
  cases now exact. Core X2-06 complete; remaining independent wide
  packed-prefill numerical coverage explicitly moves to X2-07.
  Other corrected matched cells at useful checkpoints, not a
  compulsory campaign. Prior pre-fix small-model rates not qualified
  selectors. No C64 speed superiority requirement.
  X2-04: actual order64 direct/factor scratch for27B C16=48/24,
  C32=96/48,C64=192/96MiB. Use new actual provider query and caller
  admitted workspace/table capacity, price complete geometry/fit.
  No fixed vendor64MiB ceiling or8-entry table; do not infer a full
  C64 model fit from isolated exact operator results.
- [ ] X2-07 — Larger prefill regions128/256 rows and long prompts:
  Existing packed-prefill serial/packed oracle now exact for2B
  C32/C64 and27B C32, two32-row calls including nonzero prefix.
  Larger singleton region diagnostic implemented:128/256 rows,
  shared projection/conv/attention, ordered64-token GDN subchunks
  with one private intermediate recurrent plane, original final
  candidate/completion. Actual2B R128 whole-projection exact on
  aligned320 history and real122/1016/2042 prompt state+logits;
  five Micro/Short/Everyday/Standard/Long serving outputs exact,
  TTFT0.106→0.068/0.892→0.566/2.023→1.376/57.286→45.776s
  (single samples). R256 whole and27B R128/R256 whole change
  numerical state; keeping64-row projection/sibling/compact-FFN
  shapes restores aligned exactness and2B R256 real-prompt exactness.
  R128 whole wins2B direct prefill vs R256 projection64.
  Selected2B singleton R128: explicit source-owned region geometry
  and one actual cold HIP admission retained through preparation;
  require native qualified stock full-K/ordered products and actual
  immutable/root/workspace fit. Cold Resource/Unsupported refusal
  falls back64 before physical preparation. Original ordered64 GDN,
  one private intermediate plane, actual selected plan shared by
  tokenizer/model/scheduler; no runtime override. All65..128 terminal
  sizes exact; final actual real122/1016/2042 state/logit+decode
  digests exact. Matched ABBA context18432/24GiB: all36 exact;
  TTFT Short.106456→.067966,Everyday.892460→.564855,
  Standard2.022109→1.363496,Long50.977572→44.866675s.
  Micro unchanged; +26,890,240B device workspace, host/root unchanged.
  Actual9970MiB tight fallback64 matches original inventory/output
  and dispatches; C8 and0.8B remain64, all34 additional requests
  complete. All13 final workspace phases pass at f76bc980.
  Recovery: public prefill_rows was stale64 while actual prepared
  capacity and scheduler used128. Report actual plan capacity;
  source/serving gates pass, fresh12 Micro/Short requests exact
  against previous selected/fallback outputs and dispatches;
  health rows128/64 equal prepared rows, identical inventories,
  both retire. No math/selection change or new full13 run.
  27B context4096 host-refused, context2304 fits unchanged
  policy; exact R128 projection64 real122/1016/2042 prefill
  .859→.864/7.004→7.003/16.188→16.021s (essentially tied).
  Separate0.8B R128 whole diagnostic actual10 HTTP requests,
  only Micro exact; all three medium state/logit witnesses differ.
  Not fit refusals; retain0.8B/27B original64, pursue fast exact-order
  projection geometry. Remaining: wider outer prefill cohorts and
  actual long-context stage costs/scratch economics,128/256 exact
  projection alternatives. See baseline; no blanket reject.
  9 Dec new exact-reference screen: original stock-backed12 matrix
  geometries × aligned128/256 all have explicit exact alternatives
  against tiled stock64 (two activation sets); common R128 solution
  families cut isolated GEMM device time roughly in half. Actual
  R128 full-model 0.8B and27B real122/1016/2042 terminal logits,
  all committed state domains and subsequent decode match retained64.
  Direct prefill vs retained control:0.8B .075/.537/1.098→
  .075/.371/1.179s;27B .859/7.004/16.188→1.708/5.555/12.475s.
  Not warmed matched HTTP; no automatic selector. Additional
  required model bytes23,547,904/81,981,440; roots unchanged.
  Actual0.8B warmed single paired Micro/Short HTTP exact all
  four requests including token IDs: TTFT .024458→.024109/
  .062847→.044577s; effective tok/s51.53→56.40/44.67→48.01.
  First candidate live host-fit refusal retried at same capacity
  successfully. 27B initial live host-fit refusal (2GiB requested,
  154MiB available) superseded by successful same75GiB/context2304
  warmed pair at recovered ~15GiB host availability. All8 exact:
  TTFT Micro .356886→.356847, Short .805819→.850100,
  Everyday7.106742→5.405142, Standard16.232381→12.449209s.
  Medium -23.9/-23.3%, Short slower; single pair, not selection.
  User reconfirmed retain reusable primitives: original provider
  explicit reference64 aligned128 and shared Dense borrowed64
  tiling alternate retained in main, real launch counts shared
  by ordinary/sibling/compact FFN; no new model-specific wiring.
  Stock pair refuses explicit nonbatched solution. Both models'
  six real-state/logit/next-decode witnesses exact with retained
  lowering; full13 workspace gate passes. Automatic consumers
  unchanged; partial-region order/performance, wider
  cohorts, long stages and repeat matched serving open. Review
  actual host reservation/liveness economics in X2-11; not a
  physical VRAM fit failure. Rocprofv3 serving prelaunch SIGSEGV
  is a tooling blocker, not device performance. See
  [exact-reference screen](evidence/ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md).
  9 Dec preservation audit (15 Nov–9 Dec:491 source-changing
  commits, focused recent180,145 retained experiment patches).
  Four additional reusable mechanics were absent: scratch-bounded
  packed GDN lane tiling (X2-06), stock-equivalent BF16 prefill
  solution (8 Dec), split residual/inverse two-pass RMS and
  standalone padded Q/K wave32 normalization (removed by
  f25b2233). Restored in the original shared components, not as
  model-specific candidates. Exact-reference aligned256 also
  retained under the already authenticated provider contract.
  Separate whole-stock vs ordered64 projection contracts;
  shared GDN arena/private roots; existing RMS tail and Q/K
  inverse arithmetic. Default consumers remain unchanged.
  Original2B C8 full-width8 vs tile2 vs tile2+stock-equivalent
  actual two32-row prefills and next decode: all-state/logit
  witnesses exact, actual tile2 and alternate GEMMs observed.
  Existing physical RMS and Q/K tests cover both recovered
  alternatives, original rounding/status and output extents.
  Historical CUDA kernel families, transport, WMMA and retained
  candidates are not duplicated. Unsafe/incorrect and
  superseded wiring stays removed. Symbol/diff census is not
  an exhaustive inventory of unrecorded experiments; older
  unavailable source remains as previously documented.
  9 Dec selected partial-region extension: all768 original
  0.8B/27B geometry/65..128 width cells exact against tiled64
  (two BF16 inputs). Explicit source projection-reference partition
  distinct from physical region; common cold-admitted Dense lowering.
  Six real122/1016/2042 state/logit/next-decode witnesses exact;
  direct prefill .0675/.311/.874s and .655/4.987/11.986s.
  Matched Micro/Short singleton ABBA all16 exact, eight retirements.
  Short TTFT45.686->33.924ms and806.738->551.939ms; effective
  tok/s59.732->60.366 and3.715->3.766. Additional model bytes
  23,547,904/81,981,440, roots unchanged. Select original
  0.8B/2B/27B R128 with existing cold R64 fallback. Actual
  8019MiB 0.8B fallback64 exact four requests and dispatches.
  Workspace gate complete13/13 on 01a3a05c: original11 green,
  resumed portable-release/tooling both passed.
  No new cohort or R256 model selection. Remaining X2-07:
  wider outer-region/cohort eligibility, actual long-context
  stage and scratch economics, profiler compatibility.
  9 Dec actual long-stage attribution: original2B R128,
  context18432, real16386 input. Existing device-event spans
  after submission: attention6 layers25.36/58.33/256.45/
  593.49ms at1K/2K/8K/16K frontier, vs all projections
  ~22ms and GDN~13ms. Long prefill44.489s. Target full attention
  before additional region widening. Shared grouped QK/PV:
  reuse K/V per KV head; in-place original softmax; four independent
  PV stripes with original remainder/fold; exact guarded fallback.
  No additional scratch/root/weight storage. Existing physical
  attention differential passes, isolated 128-query16K
  98.192->58.648ms exact, grouped PV alone96.592->83.352ms.
  Original fused route and independently reusable variants retained.
  Select grouped four-head sharing for rows>=16/frontier>=1024.
  Actual2B R128 Long16386 prefill30.044s exact state/logits/next
  decode. Matched serving ABBA Long TTFT44.710->30.274s,
  effective2.291->3.151tok/s, all12 exact and four retirements.
  Micro/Short original route, model bytes unchanged8052825012.
  All13 workspace phases pass. Prior01a3a05c gate completed via
  portable-release/tooling resume. No fresh vLLM comparison;
  historical5.380s Long remains far ahead. Next cross-query tile
  reuse and softmax/PV traffic; wider region/cohort after that.
  9 Dec cross-query reuse: independently parameterized shared QK/PV
  row tiles and packed BF16 probability layout. Existing scratch
  only; source accumulation/tree/exception path preserved.
  In-place packed overwrite race corrected with uniform tile
  read barrier. Existing differential exact. Synthetic128-query
  8/2 heads: 16K grouped QK1/PV1 58.933ms -> QK4 54.102,
  QK8 52.279, QK16 51.450ms. QK16/PV1 selected for
  capacity>=8192; cold prepare tile16 and original row remainder.
  PV2/4 and packed layout exact but not selected at16K;
  retained reusable variants. Actual2B Long16386 R128 direct
  prefill30.044->27.726s, complete state/logits/next decode
  exact, unchanged model bytes. Matched singleton ABBA all12 exact,
  four retirements, Long TTFT30.146->28.003s (-7.11%),
  effective3.162->3.351tok/s, Micro/Short unchanged route.
  All13 workspace phases pass after lint-only correction.
  Next: reduce repeated arithmetic certification and actual
  long-row softmax/PV cost before further outer-region/cohort
  widening. Historical vLLM5.380s; no fresh matched vLLM arm.
  9 Dec largest-stage native attention screen: selected previous
  QK16/PV1 at16K QK11.185, softmax8.926, PV30.903ms; target PV.
  Qualified IEEE mode: native exact four-stripe PV, original
  source BF16 certification at producer/load, native QK tree,
  shared SLEEF exp polynomial and ordered normalization. No new
  scratch/root, numerical contract or provider. Existing physical
  fault differential and isolated128-query screens exact. Native
  QK/PV51.258->30.444ms; native softmax30.351->24.377ms;
  4-key Q reuse24.324->21.596ms (QK7.597/softmax2.932/
  PV10.824ms). 1/2/4-key and multiple PV row/dimension variants
  retained; larger PV tiles lose vs simple64-dim. Selected route uses
  native4-key/16-query QK, native softmax, nativePV1-row/64-dim
  on existing8/2 long-capacity grouped eligibility. Actual
  Long16386 R128 direct27.726->15.582s, full state/logits/next
  decode exact. Matched native ABBA all12 exact, four retirements;
  Long TTFT27.921->15.489s (-44.53%), effective3.357->5.125tok/s,
  unchanged model bytes/dispatches; Micro/Short prior route.
  Reattribute real whole-model stages after this large change;
  focus largest remaining costs, not small tile/dispatch wins.
  Fresh optimized vLLM single arm: Micro38.548ms, Short53.055ms,
  Long5.443s (native2.85x TTFT), same prompt lengths/BF16/context/C1;
  differing warmup and numerical policies, outputs8/44/142 vs
  native8/43/121. All13 workspace gates pass.
  9 Dec next-stage revisit: X2 already occupied by unrelated
  GPU work (about14.3GB resident,100% busy; not an owned job).
  No physical profile, R256 or performance result from this turn;
  keep selected2132d7fe arithmetic unchanged. Actual fresh vLLM log
  admits8192 prefill tokens; native region128. Read the installed
  BBS TN Euclidean table: original2B512x2048 K/V selects cyclic
  SU32 through the reference128 region, linear SU0 at256. At512/
  1024 other large projections also switch. R256's old whole-model
  numerical failure is not a blanket wide-region loss. Prepared
  a run-local R256 reference64 candidate: existing staggered pair
  retains cyclic K/V independently of outer row count; explicit
  candidate stock solution for wider linear shapes, checked same
  cold admission and original recurrent64/state owners. Indices
  are hypotheses until actual source/operator comparison. Prepared
  independent compact-FFN prefill candidate reusing existing
  exclusive-edge primitive, no new workspace. Combined candidates
  pass L5 HIP CLI cargo check, temporary overlay reversed. Neither
  selected; no new production primitives or fixtures required.
  Resume when X2 is idle: run-local `tmp/zg-prefill-cost-revisit/
  replay.sh` from repo (invoke with bash, route `profile` first;
  samples10 actual regions using existing event/witness path).
  Then `projection` screens actual original2B BF16 matrix shapes
  at255/256/512/1024 against tiled64, and `wide256` compares real
  Long all-state/logits/next-decode. `compact-ffn` is independent;
  measure if residual projection/FFN cost warrants it. These
  overlays and scripts remain unselected ignored scratch, not
  new production knobs. Reassess largest absolute stages first.
  9 Dec X2 available; recovered replay completed. Actual sampled
  Long stage integral estimates attention7.935s, projection2.905,
  GDN1.665, FFN activation1.145, conv.882; prior exact state.
  Same original2B five stock-backed shapes,20 tested widths
  255/256/512/1024 cells exact with explicit provider solutions
  against tiled64. Whole Long state/logits/next decode exact
  R25613.821s, R51213.568s, R102417.833s (last two compact FFN).
  Retain explicit wider capability, don't select1024/512 for
  negligible/lost measured speed. Shared packed temporal V
  plane, one pack per complete attention, original widened roots
  and four ordered stripes/left fold. Existing fault differential
  exact. Whole128-query attention at16K21.367->15.279ms including
  packing; 1K .909->.794ms,8K7.490->6.289ms. Other row tiles/
  packed P retained. Candidate cold R256 original2B long-context
  singleton, priced packed plane, existing compact FFN for >128
  rows, R128 then R64 fallback. Assembled actual122/1016/2042/
  16386 prompt state/logit/next decode exact to prior references;
  Long direct11.964s vs15.582s. Model bytes+70,557,696
  (region51,683,328, packedV18,874,368). Matched native ABBA
  all12 exact, Long15.374->11.947s, effective5.151->6.030tok/s,
  dispatches230143->186503; Micro/Short unchanged within1%.
  Previous fresh vLLM5.443s, now2.19x Long TTFT; not rerun.
  Next reprofile remaining absolute stages; prioritize further
  shared attention and dense/GDN/FFN savings. No automatic
  R512/1024 selection. Actual11800MiB budget selects original
  R128, all three prompts exact output/dispatches and retirement.
  Workspace initially10/13; deferred acquisition, portable-release
  and tooling all passed on resume, accepted6ca3a65d now13/13.
  Projection screen all20 completed; immediate idle check exited1,
  later idle verified before next job.
  9 Dec interrupted packed-QK continuation (uncommitted L5):
  actual R256 Long stage integral estimates attention5.917s,
  compactFFN2.110, GDN1.623, conv.869, projection.725, remainder
  .489; direct11.899174s, prior full-state/logit/next-decode exact.
  Shared vector-packed Q/K, original two partials/XOR tree with
  packed gfx1151 DPP, parallel ordered-stripe maximum using
  existing shared tile; preserve existing widened/packedPV and
  2/4/8-key alternatives. Existing fault differential and exact
  256-query 1K/8K/16K screens pass. 16K whole29.384->25.8575->
  22.9705ms with packing, successive isolated screens only.
  Candidate L5 nine-file diff matches retained selected.patch;
  all13 assembled workspace phases passed. X2 clean/idle at
  6ca3a65d. Final candidate model build/state/HTTP never started:
  malformed tool call, not a runtime failure. Preserve uncommitted
  source and recovery patch. No new TTFT baseline or actual fit.
  Recovered and selected: assembled original2B Long16386 R256
  terminal logits, all state domains and next decode exact,
  direct10.422544s vs previous11.963995s. Matched warmed native
  ABBA context18432/24GiB/C1, all12 exact IDs/text/usage/finish;
  Micro43.170->44.708ms, Short67.225->67.680ms, Long11.906744
  ->10.511556s (-11.72%); effective Long6.042->6.491tok/s,
  both candidate samples faster than both controls. Dispatches
  186503->187235; real time win, not a dispatch-only change.
  Actual model bytes8123382708->8143305652 (+19MiB), roots,
  host/context unchanged. Actual11800MiB fallback R128
  model8052825012B and all3 outputs/dispatches exact to retained
  tight control; all5 processes clean retirement. Exact nine
  source bytes match recovery patch, full13 gate reused. Prior
  vLLM5.443s remains historical, ratio1.93x. Signed runtime
  3d783c0f; X2 synced by verified bundle. Actual Long profile
  direct10.434289s, exact full-state/logits/next-decode. Same
  ten-region interpolation over64 full calls (terminal2 excluded):
  attention5.829->4.437s, compactFFN2.109->2.133, GDN1.627->1.647,
  conv.869->.882, projection.750->.698, rest.491->.478;
  total11.675->10.275s. Attention still43.2%, nonattention5.838s.
  Compiler scheduling screens: separate RN mul/add packedPV
  and builtin fused packedQK; both existing physical fault
  differential and exact1K/8K/16K outputs pass. ABBA medians of
  whole256-query16K attention23.507->22.932ms (PV) and
  23.331->22.924ms (QK); small gains only, not selected, no
  actual-model comparison for these alternatives. Retain L5
  tmp/zg-pv-schedule and tmp/zg-qk-schedule screen.patch/replay.sh;
  X2 corresponding logs. No new production wiring/fixtures.
  Prioritize significant exact FFN/GDN/conv and attention data
  reuse improvements; do not repeat completed gates for unchanged
  runtime. Actual Long compact FFN split replay exact, direct
  10.526678s; integrated2.148778s: activation1.156755s (53.8%),
  gate/up.666010, down+widen.311807, input pack.014205.
  Attention4.438168, GDN1.643430, all stages10.281643.
  Next inspect real activation lookup/source mode and generated
  arithmetic; screen exact native/vectorized packed SiLU*up and
  table path using existing FFN differential, then real state
  and serving if substantial. Preserve both BF16 rounding
  boundaries, sticky faults and physical ownership. Diagnostic
  overlays in L5 tmp/zg-ffn-stages, X2 profile.log, no runtime
  selection. No marginal scheduling replays without a new reason.
  9 Dec selected device-initialized SiLU lookup and native packed FFN:
  actual host preflight mandatory16.394GB, limit17.180GB, already
  reserved2.547GB, immutable fit and FP environment true; optional
  host table declined by remaining-vs-complete-envelope guard.
  No relaxation of host accounting: generate shared exact SiLU
  table directly in original admitted immutable device view;
  256KiB, same layout, cold prepared kernel, original init fence,
  no new host staging. Native finite BF16 multiply uses existing
  IEEE mode; exceptional/portable paths and both BF16 roundings
  retained. Existing all65536 table words and compact FFN fault
  differential pass; 256-row6144 isolated direct705.819us,
  lookup40.492us, native lookup17.875us. Actual Long16386 full
  state/logits/next decode exact, direct10.513955->8.312588s.
  Matched R256 native ABBA: Micro44.543->39.139ms,
  Short67.747->52.632ms, Long10.479670->8.258171s (-21.20%),
  Long6.500->7.426tok/s (+14.25%), dispatches187235->182879.
  All12 exact IDs/text/usage/finish, no errors/refusals. Shared
  table also activates qualified cached/gated paths; combined
  result. Actual11800MiB R128 fallback all3 exact, Long12.656s
  single sample; model required +256KiB, host/roots/context
  unchanged. All5 serving processes retire; source/GPU gates
  pass. No new wider/other-model benchmark or fresh vLLM arm;
  historical5.443s ratio1.52x. Post-selection actual Long split
  profile exact, direct8.422469s, ten-region integrated estimate:
  attention4.463s (54.7%), GDN1.364, other projection.729,
  compact FFN1.048 (activation.040, gate/up.684, down.310,
  pack.014), conv.067, rest.494; total8.163s. Activation
  1.157->.040 and conv.881->.067, GDN1.643->1.364.
  Next target material attention data/producer reuse, GDN and
  projection/FFN actual costs; preserve source arithmetic and
  cold admission. Do not repeat marginal QK/PV scheduling trials
  without a new mechanism. Other model and cohort work stays open.
  9 Dec selected wave-uniform packed QK/PV and temporal probability
  reuse. Existing exact fault differential and 256-query1K/8K/16K
  screens pass. Certified exact BF16 FMA with V/P exponent bounds
  and separate RN fallback: 16K23.691->23.285ms whole, small
  gain; retain safe run-local implementation, no cert selector.
  In-place complete16-token stripe-major P (widened/packed BF16),
  original score pitch and read-before-permutation barrier; vector
  read aligned with packed V. Scalar wave coordinate reuse reduces
  address overhead. Combined widened temporal1-row/native4-key
  screen8K10.1925->8.5875ms,16K23.2305->20.978ms. Static four-head
  unroll marginal; packed temporal slower at16K, wider widened
  marginal. Preserve exact reusable variants, no extra prod knobs.
  Select shared wave-uniform coordinate and widened temporal P
  only on packed V complete16-token route; prepare both temporal
  and original fallback, no new scratch or dispatch. Original
  state, BF16 boundaries, QK tree, PV stripe/fold and faults
  unchanged. Actual Long16386 direct8.312588->7.481749s exact
  complete state/logits/next decode. Matched native ABBA C1/R256:
  Micro39.353->39.412ms, Short52.882->52.683ms, Long8.246578
  ->7.543426s (-8.53%), effective7.434->7.775tok/s (+4.60%).
  All12 exact IDs/text/usage/finish, zero refusals/errors, both
  candidate Long samples faster than both controls. Model memory
  and dispatches unchanged. Actual11800MiB R128 all3 exact
  outputs/dispatches and unchanged inventory; Long12.621s single
  sample, not a matched gain. All5 retire; source/GPU gates pass.
  Historical vLLM5.443s ratio1.386x, no fresh comparator. Reuse
  diagnostic overlays in tmp/zg-pv-certified, zg-pv-temporal,
  zg-attention-uniform and selected runtime replay in
  zg-attention-temporal-selected. Post-selection actual Long profile
  exact, direct7.533772s, ten-region integral estimate: attention
  3.782s (prior4.463, -15.24%, now51.0%), GDN1.353, FFN1.032,
  other projections.704, conv.066, rest.483; total7.420s.
  Next isolate GDN substage costs and material exact attention
  data/algorithm reuse; no repeat of marginal scheduling screens.
  Historical comparator gap2.100s; broader models/cohorts open.
  GDN substages measured on actual Long; selected shared in-place
  paired inverse apply (provider TRTRI unchanged) and qualified native
  softplus/negative-exp/Gram arithmetic. Exact physical screens,
  original2B full witness and ABBA; Long7.548425->7.230382s,
  micro39.087->37.522ms, short52.290->49.558ms. Long4626 fewer
  dispatches; same inventory and exact tight R128 fallback.
  Historical vLLM gap1.787s; remaining attribution and broader
  model/cohort qualification open. See current baseline; next
  profile selected stage costs and pursue material exact attention/
  producer reuse and remaining GDN/FFN, not marginal screens.
  Fresh benchmark checkpoint on unchanged `5c24b894`: 85 completed
  observations/924 requests; unique 45 native and 36 vLLM cells of 105,
  36 paired. 27B Short C16 deadline incomplete, not fit refusal. All
  owned providers retired; actual measurements and historical checks in
  [CURRENT_BASELINE](../../docs/CURRENT_BASELINE.md). Full matrix remains
  open: 27B wide vLLM, native Short C16/32/64, 2B C64, medium/Long wide
  populations and 27B Long. User explicitly stopped broad matrix;
  use targeted experiments instead. Historical 2B C1 identity exact; C32
  exact inputs with output differences. No full consistency or parity claim.
  9 Dec priority reset: [physical attribution and architecture](../cpu-gpu-optimization/ROCM_PARITY_ARCHITECTURE_2026-12-09.md). First extend
  measured exact packed attention to 1K/2K and R128, price actual
  geometry, eliminate historical KV repacking/append copies. Separate
  independent GDN chunk preparation from exact recurrent carry;
  wide vocabulary producer-local reduction and graph replay. No
  silent numerical contract changes.
  [Historical compact KV handoff](../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-docs-full-comprehensive-handoff-2026-12-09-kv-storage-md)
  and [detailed history](../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-docs-rocm-kv-storage-history-and-open-work-2026-12-09-md).
  Final35c8d9d6 recovery revalidated: all88 exact, state and scoped
  gates pass; synchronized, idle. No repeated recovery required.
  [Previous packed attention handoff](../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-docs-full-comprehensive-handoff-2026-12-09-packed-attention-md)
  is historical; old overlays not current work.
  Continue shared projections/attention and exact-order variants
  before changing recurrence/reduction semantics.
  Target 27B TTFT and singleton bandwidth plus small-model C1/C8.
  X2-06 actual27B C64 Micro dispatch cut77.1% via smaller GDN
  lanes did not improve TTFT/throughput; larger prefill shapes did
  not fit that tile path. Investigate peak mandatory activation and
  projection scratch, actual provider-stage timing and preserved
  optional immutable stock-BBS padding under real fit, rather than
  repeating launch-count-only optimization.
  Realistic2B C1 initial smoke shows 16K TTFT52.702 vs optimized
  vLLM5.380s;1K0.898 vs0.167s,2K2.062 vs0.396s. Use the new
  real-text profiles for meaningful long-prefill checkpoints.
  Revisit retained two-activation-tile/stock geometry screens only
  with narrower shape/regime selection or changed stage economics.
  X2-04: actual128 single-panel factor supported; >128 factor is
  a layout/implementation boundary, not workspace rejection.
  Direct256/768 batches exact at256MiB; query direct512/3072
  needs960MiB, unexecuted. Keep64-token exact subchunks first.
  9 Dec user correction: small repeatable net-positive, low-cost
  changes are valuable and compound. No arbitrary minimum speedup
  or universal no-harm rule across different regimes. Reopen scoped
  candidates in [compounding review](evidence/PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)
  before/alongside larger architecture work, not a separate full matrix:
  QK/PV compiler-visible exact scheduling, narrow two-activation-tile
  singleton, retained gate/up fusion and paired placement, surviving
  decode head-prep, bounded exp/two-pass RMS on actual residual work.
  Reuse existing physical tests; validate coherent batch once, not
  per-helper. Retain true losses and correct actual numerical faults.
  First compound recovery: packed QK/PV compiler-visible exact
  schedules, narrow singleton two-activation-tile partial regions,
  adjacent compact placement in existing aligned disjoint arena.
  Actual7 state/logit/next decode witnesses exact;36 singleton
  ABBA requests exact. 2B Long7.347->7.027s (-4.36%), commands
  178253->177101;0.8B dispatches -3.5..3.7%, rate near-flat.
  Wide40 waves/704 complete,339/352 B matched observable histories
  exact,13 unmatched; Micro fully aligned in both arms.
  Tight full-R128 reuse lost; partial-only still slowed Short.
  Restrict Stock reuse to prepared region>128 and Reference64
  to original partial<=64, leaving other recovered paths unchanged.
  Old fused gate/up, two-pass RMS and bounded portable Gram all
  exact but now substantially slower than current native operator;
  keep primitives, don't restore superseded consumers. See baseline.
  Second compound recovery: once-per-invocation rotary trig across
  attention layers, dedicated existing scratch extent (small increase
  explicitly admitted). Seven actual cross-binary small-model
  witnesses and ragged2B C2/4/8,0.8B C32 exact. Native stock-order
  27B M48/1024 K5120 N1..64 exact128 cells; widen selected native
  pair rather than pointer-array stock. Actual27B C16 full/compact
  ragged oracle passes. Actual native ABBA27B C32 +0.94% pooled
  rate, TTFT +10.9ms;2B C8 -1.79% rate,+4.69ms TTFT.
  All160 exact outputs and all8 clean retirements. Retain small
  trade-off for simpler reuse; no universal speedup claim.
  Large27B stock FFN pair has isolated6%
  signal; revisit with native wider cyclic projection work and
  actual guard economics. Small stock pairs superseded;0.8B FFN
  pair slower. CUDA screens separate. Resume main medium attention/
  producer reuse and architecture plan; no broad matrix restart.
  Medium native attention recovered for measured8Q/2KV: actual
  frontier64+ and rows32+, packed scratch independent of region
  and optional within remaining real budget; original widened
  fallback. No new kernel. Existing fault/operator screen exact;
  seven actual full-state witnesses,40 singleton ABBA exact.
  2B Everyday.329813->.223620s/Standard.518762->.455310;
  0.8B Long10.870327->7.188441s (+18.4% rate).
  0.8B scratch+36.5MiB,2B R256 unchanged; tight R128 partial
  capacity12000 fits. Final long widened tile retains old16-row
  reuse; actual tight Long10.497s and all tight outputs exact.
  C8 Short ABBA32 requests exact,148.39->148.85tok/s near-flat.
  Source/GPU checks pass. See baseline.
  27B 24Q/4KV generalized via same static grouped QK/PV templates,
  optional scratch, exact existing differential and all ten
  physical operator geometries. Original27B R128/context2560/75GiB
  three full-state/logits/next-decode witnesses exact; actual native
  A/B all8 requests exact. Everyday4.124->3.326s, Standard
  10.166->6.846s (-32.7%), effective rate +5.4%, scratch+11.5MiB.
  Micro flat; source/GPU gates pass. No fresh wide/Long fit claim.
  Canonical compact BF16 KV selected: existing typed
  physical state, shared singleton/member append (certify source,
  pack new, retain original +0 tail), direct compact K/V loads,
  optional query-only packing. No extra cache; logical state and
  private publication/retirement unchanged. Remove redundant
  production scratch selector, retain reusable widened/packed
  primitives. Ten original full state/logits/next-decode witnesses
  exact, ragged2B C2/4/8 and0.8B C32 pass. Actual admitted model
  -900MiB each small model at context18432,27B -650MiB at2560;
  existing root reserve -864/-640MiB respectively, host upper lower.
  Existing physical attention differential and seven screens exact,
  direct path near-flat or better except modest2K operator loss.
  Source/GPU gates pass after final selector cleanup. Native
  2B ABBA16 and0.8B A/B8 exact;2B Long6.964->6.798s,
  effective8.073->8.456tok/s,0.8B Long7.165->6.595s,
  10.694->11.502tok/s (single pair). 27B direct full state
  exact but Short negative single sample, medium near-flat;
  no new27B service gain claim. All owned tests/servers retire.
  Reused-root zero suffix: retain physical known-zero bound on
  retired whole pooled backing, consume on original exclusive
  write, renew only after validated completion. Compact singleton/
  member append covers actual frontier plus previous dirty tail;
  fresh/unknown full write, physical +0 and private ownership
  retained. Seven small-model state witnesses and existing ragged
  oracles pass. Native2B ABBA16 and0.8B A/B8 exact;2B Short
  +6.76%, Everyday+8.28% effective rate,0.8B +9.44/+11.54%
  single pairs. Same dispatch counts and admitted bytes. Source/GPU
  checks pass. Final Long->Short reuse exact and all3 original27B
  state witnesses exact. Actual C8/context18432 ABBA all64 exact:
  Micro184.702->222.637tok/s (+20.5%), Short127.441->151.152
  (+18.6%), p95 Short541.092->496.504ms; same widths/dispatches.
  All owned GPU work retired. Active prefix copies remain; existing CUDA page
  gather/scatter bridge not a direct HIP performance path.
  Next direct compact page-aware append/attention using existing
  immutable page ownership and partial-page COW, no duplicate
  canonical cache or capacity-wide staging. Then exact tiled
  attention, independent GDN and shape-stable scheduling.
  Direct compact HIP paging selected for native2B long-capacity C1 R256
  and C8 R64 (active8/cohort8), aligned >=16K page128, original cold
  contiguous fallback. C8 unforced Micro/Short/Standard all24 exact.
  Batched single-page append and single-query direct attention reuse
  original math, one actual page table and member-axis QK/normalization/PV.
  Actual2B page16/context512 ragged C2/4/8 exact/withheld, boundary
  temporal and fresh-page cases. Actual27B page16/context512/75GiB
  C2 six-head oracle exact, withheld/full/packet. C8 page128/context18432 ABBA all96
  exact same widths; rate +0.87/+1.75/+3.39%, dispatches
  5202->3690/68689->56659/82361->67901, Micro TTFT+7.30%,
  Short-1.01%, Standard flat. Preserve measured gains and negatives.
  Aligned multi-query member prefill: original grouped QK/PV,
  packed-Q in existing projection scratch, compact score tile and one
  table per invocation. Actual native2B C2 same-shape cross-binary
  64/128/145/146 complete state/readout digests exact, withheld/following
  decode. Fresh C8 ABBA all96 exact identical widths: Micro+2.88%,
  Short-0.12%, Standard+0.10%; Standard commands67901->62117 (-8.52%).
  Broad Long rejected (TTFT+58.48%, rate-35.27%, two matching-visible-
  history output differences). Scoped 8Q/2KV route requires whole
  preferred grouped tile fit, preserves previous per-member fallback;
  Long p95 TTFT58.526746 vs58.522644s, rate8.1729 vs8.1672, saves8784
  commands, all6 matching-visible-history requests exact, 2 different
  histories remain unmatched. No new six-head multiquery selection.
  Grouped member subtiles + direct temporal PV R4 + aligned K page
  address hoist screen: actual fixed-shape C8 16017/next decode all48
  complete state/readout digests exact. Actual Long A/B rate-7.83%,
  p95 TTFT+7.49%, dispatch-6804; four output differences, one with
  same visible history. R4 rejected. R2 fixed C8 all48 digests
  exact, reversed BA Long7.7445->7.6771tok/s (-0.87%),
  TTFT61.262554->61.693745s, same -6804 commands. Four output
  differences, two matching visible histories. R2 rejected too.
  Keep db77d1d8 runtime; retain both run-local candidate patches
  and raw results in tmp/zg-grouped-long. Source/GPU gates pass
  for both candidates, no new runtime selection.
  Previous pending native-ui/acquisition/portable-release/tooling
  phases passed on resume. Next target actual Long stage cost and
  exact tiled attention/materialization, independent GDN, wider
  projections and shape-stable scheduling; do not keep an unmeasured
  or regressing variant merely because dispatch counts decrease. C8 Long
  host-admission recovered: scope
  PromptBounds.scratch_bytes to actual worker tokenization, keep
  original durable prompt/presentation and source owner, validate
  returned Vec storage bound, typed deferred scratch refusal.
  All134 engine tests pass; actual native2B C8 Long cap64 all8/8
  completed, peak8, complete IDs, no errors/refusals, original16GiB
  host limit,512 output, pre/post host reservation identical.
  Host-only control and scoped path all8/8 complete. No new vLLM
  or host budget change. Do not repeat unchanged witnesses merely
  for evidence.

  10 Dec actual accepted C8 Long attribution:
  [trace and QK screen](evidence/ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md).
  Same real Long corpus/cap64, R64/page128/context18432/24GiB/16GiB.
  Fresh HTTP58.218s/8.217tok/s; SDK trace all8 exact IDs to HTTP,
  same397642 dispatches,52.277s GPU kernels. QK16.794s first,
  FFN9.089, PV8.127, other projections5.706, softmax3.322,
  GDN ordered carry2.991/preparation2.758, conv.725, rotary.115,
  append.018; GPU gap10.658, outside HIP9.214. Correlated launch
  costs overlap GPU; full CPU-side table validation/scheduling
  attribution remains open. Isolated QK page hoist + combined
  lane-zero write section passes all48 fixed-shape state/readout
  digests; actual BAAB Long TTFT59.171->56.893s (-3.85%),
  rate8.092->8.393 (+3.72%), same397642 dispatches. All96
  requests complete; paired Micro/Short32/32 exact; Long5/8 and8/8,
  unchanged A/A6/8, B/B6/8. One cross-arm mismatch with matching
  visible history (historical untraced comparison).
  User accepts sub-1% short throughput costs for repeatable
  Long gains. Extended C8 Everyday/Standard and C1 Everyday/
  Standard/Long ABBA all100 complete,50 matched exact, unchanged
  inventories and commands. C8 Everyday TTFT-1.17%/rate+0.02%,
  Standard-0.71%/+0.26%; C1 Everyday-0.55%/-0.63%,
  Standard-0.61%/-0.06%, Long-5.27%/+3.97% (both B faster).
  Actual real C8 Long normal/reverse SDK traces all760 ordered
  calls match across arms,16/16 complete ID sequences exact.
  Both arms change the same five sequences on reversing member
  order; actual baseline shape sensitivity, no demonstrated
  candidate arithmetic difference on matched ordered calls.
  Original SDK retirement and existing direct-page/compact-attention
  physical differentials pass. Select the tested one-file shared
  primitive without new thresholds; all13 final assembled workspace
  phases passed.
  Prior untraced HTTP differences not retrospectively resolved;
  shape-invariance remains X2-09.
  Continue exact tiled attention and shape-stable execution without
  reapplying rejected subgroup/PV changes. Retain X2-08–13.
  10 Dec real-workload retest review:
  [specific prior results and rationale](evidence/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md).
  Scratch-bounded smaller GDN lane tiles: actual2B C8 R64/page128/
  context18432 at tight14256MiB/16GiB host, same cold upper and
  resource bounds. Full R64 mandatory126943232B + full arena
  81986048B exceeds cold remaining178539872B; tile4 40993024B fits.
  Reuse332b3509; largest prepared fitting width down to2, then serial.
  Actual trace ABBA Everyday/Standard/Extended cap64,96 requests,
  all48 matched outputs exact and equal width counts. TTFT
  -2.12/-1.64/-1.37%, rate+.98/+1.09/+1.18%, dispatch
  124095->88995/164041->91501/551399->254219 (-28/-44/-54%).
  Actual173 R64 C8 calls per arm serial->tile4, all4 processes retire.
  Existing real2001-token model witness all32 complete state/
  readout digests exact, withheld terminal and next decode; both
  actual retired. Clean uninstrumented BA Standard/Extended,
  all32 requests complete,16 matched exact, same counts/fit.
  TTFT-2.62/-1.91%, rate+1.79/+1.70%, same dispatch reductions.
  Select shared largest admitted tile>=2; all13 final assembled
  workspace phases passed.
  Full-width fit and decode unchanged. 27B C64 larger-row scratch
  fit/economics (old Micro -77.13% commands, Short path unexercised)
  remain separate; no new wide/27B speed claim. R512 current
  direct paged singleton/context18432/24GiB/16GiB: initial ABBA
  all48 complete/24 paired exact; Long TTFT-3.40%/rate+2.28%,
  but Everyday TTFT+36.23%, Standard+9.79%. Root cause large
  terminal257..511 projection fallback to tiled64. Reuse original
  exact-reference provider solutions; all35 five-shape operator
  cells at257/320/383/384/449/500/511 exact on two patterns,
  1.92..6.91x operator speedup. Extend original2B range65..512,
  other shapes/order unchanged. Refined BAAB all48 complete/
  24 matched exact, TTFT-4.37/-3.91/-5.25/-4.96% and
  rate+.84/+1.56/+3.11/+3.68% on Everyday/Standard/Extended/Long;
  dispatch-3.28/-4.86/-8.88/-9.92%. Both B beat both A.
  Same host/root upper, model upper+104480768B. Select only
  admitted R512 direct-paged singleton with original R256/R128
  fallback. Existing full-state oracle on actual1016/2042/8197/
  16386 inputs: all4 terminal state/logits/next-decode digests
  exact, withheld terminal proposals preserve prior binding and
  domains, both model retirements pass. Tight11008MiB selects
  original R256/page128; both Standard/Extended outputs exact
  to full-budget R256. All13 final assembled workspace phases
  passed; refined R512 selected.
  R1024 prior measured loss unchanged. Fresh all-six-profile2B
  C1/C8 matched HTTP baseline and actual native/vLLM physical
  traces: [current refresh](evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md).
  C1 Extended2.238/2.282s TTFT,16.931/13.092tok/s; Long
  6.422/5.301s,7.963/6.895. C8 Extended20.928/22.952s,
  21.643/18.845; Long57.831/45.446s,8.261/9.869.
  C8 Long actual QK14.695s,PV8.487,normalization3.398
  (52.1% device work), FFN+other projection15.076s, GDN5.775s.
  Native device50.978s/gap10.731s; vLLM offline device54.552s/
  gap.163s, different default prefill batch limit (16384 vs HTTP8192).
  Continue exact tiled QK/PV with original reduction and page
  ownership; optimize actual host gaps concurrently via X2-08/09,
  since aggregate device work is already competitive in this
  diagnostic. At8K projection/FFN is the largest combined group.
  Fresh 0.8B C1 R128 six-profile comparison: Extended TTFT
  2.344/1.801s,15.458/17.222tok/s; Long6.635/4.342s,
  6.371/8.397. Reprofile smaller-model fixed costs and qualify
  its original geometry/state before widening; no automatic 2B
  R512 transfer. Reattribute surviving
  shared prefill producer/placement work and exact wider projections
  rather than reapply old47-token selectors; isolate stock-equivalent
  geometries and remaining narrow reuse against current native paths.
  Group/table and PV-only alternatives may be screened independently
  if measured residual justifies it; combined R4/R2 Long losses
  remain rejected. No duplicate recovery of already-selected QK.




  11 Dec aligned packed-paged QK writer: same four-key wave/
  reduction, BF16 round/scale and masked-dot certification; aligned
  full four-score vector store and shared wholly-visible causal
  check, original scalar fallback for ragged/misaligned/other paths.
  No new kernel, scratch, dispatch, admission or owner.20 actual
  operator cases bit-exact (8Q/2KV and24Q/4KV incl misalignment),
  original status/guards. Actual integrated16K450.383->405.344us.
  2B C8 clean ABBA all192 complete; same work and retirements.
  TTFT+.626/+.570/-.075/+.518/-1.353/-2.423%, throughput
  -.552/-1.217/-.118/-.310/+1.348/+2.299% (Micro through Long).
  Both B beat both A at8K/16K; modest Short trade-off, no
  arbitrary micro veto.94/96 paired outputs exact, all80 through8K;
  Long A/A6/8, B/B4/8. Full-state48/48 and ordered Long replay
  760/760 calls/16/16 outputs exact; same reversal variation.
  All13 final assembled workspace phases passed; selected. Next reprofile selected8K/16K,
  target remaining exact PV/projections and real host gaps with
  X2-08/09. No static model-specific selector, no repeated
  grouped R4/R2 path or new vLLM claim.
  [Actual results](evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-aligned-packed-paged-qk-score-stores-11-dec).

- [ ] X2-08 — Compact greedy HIP graph replay, reuse prepared/capture
  ownership primitives, actual capture/provider/stream legality,
  stable controls and original graph completion/fencing. Compare
  real host dispatch and graph children, not launch count alone.
  Fresh actual C8 Long native433679 kernel events,50.978s
  device-active and10.731s device gaps; vLLM offline30446
  events,54.552s device-active and.163s gaps (different
  prefill batch defaults, not strict schedule equivalence).
  Gap intersection C8 Long1.428s inside HIP APIs/9.304s outside;
  10060 trace-correlated table copies .019s device/.348s inclusive
  enqueue API, not full host binding cost. Localize remaining gaps
  before changing table architecture. All fresh HTTP175/176 complete,
  87 paired inputs/caps; 27B C1 Standard vLLM deadline timeout,
  wider cells and 27B Extended/Long not refreshed.
  Actual host localization follow-up: original C8 SDK A/B resident
  ordered enqueue4.330717/4.333139,5.776166/5.744596,
  23.421680/23.508344,61.388159/61.374354s,32/32 exact outputs
  with identical forward dispatches. Long external blocking calls
  65771→2669 but neutral window; actor-only placement not selected.
  Separate detailed original 8K/16K pass exact16/16; binding actor
  2.854619/12.687849s, write_to_gpu2.652243/12.022429s incl
  device waits (92.9%/94.8%); page lookup/sort/guards small.
  Actual shared staging drop queue waits previous fence on rotation.
  Localize exclusive fence waits, screen bounded coalesced/flight-owned
  table staging only with original checks, immutable staging/guards,
  completion/error retention and stability pacing preserved. Never
  increase HIP integrated max_bytes_count16 (32 historically hung),
  bypass retirement, or weaken capture legality. Measure actual
  gaps and HTTP2K/8K/16K; no predicted12s recoverable.
  See [host follow-up](evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-actual-host-submission-and-page-binding-10-dec).
  Scoped actual table wait measurement: Long write_to_gpu11.882s,
  11.725s nested fence waits, .141s driver copies. Table-only coalescing
  within original combined extent and same queue limit reduces bindings
  10290→2280, wait11.725→.001s; unchanged per-member math. SDK 2K/8K/16K
  all24 paired outputs exact but neutral elapsed; clean HTTP all24 exact,
  Long TTFT-.46%/rate+.39%, 8K flat. Traced Long8/8 exact, active
  50.654→50.643s/gaps11.233→10.913s. No repeatable speedup; preserve
  tested patch unselected, no new state-domain claim. Do not increase
  APU count or bypass completion. In actual trace 379 DtoH→HtoD
  gaps>=1ms sum9.122s/8.836s. Final accepted-path339 cohort lap trace
  pre7.143s and post1.034s, validation/access/submit/body-entry
  3.968s, candidate/workspace2.503s, binding.573s, queue.007s.
  Recovered borrowed cohort plan: retain original Cold owner,
  borrow exact invocations/states and validated maps; validate
  topology/domain/layout/role/source/generation/read init once and
  whole workspace/root/extra scratch union before submit. Keep exact
  armed-flight lease/access, actual ledger/ownership/Ready/fault
  checks at original boundaries. No persistent cache or changed math.
  Actual clean ABBA 2B C8 R64/page128/context18432 cap64, all128
  complete,61/64 pairs exact; three historical untraced Long
  differences. TTFT +.275/-.836/-1.270/-1.039%, rate
  +.662/+1.399/+1.496/+1.226% on Everyday/Standard/Extended/Long,
  same forward dispatches, both B rates beat both A. Real aligned
  Long all48 complete state/readout/next-decode digests exact.
  SDK normal/reverse all760 ordered calls and16 matched sequences
  exact; same five changed lanes in both arms on reversing arrival.
  Original retirement checks pass, baseline shape sensitivity
  remains X2-09. Fresh339 cohort boundary laps,8/8 IDs exact,
  same397642 forward/434293 actual kernels. Window61.512→60.533s,
  gaps11.137→9.980s, host boundary8.178→7.059s. Workspace/access/
  body-entry grouped4.195→3.169s; remaining workspace+proof2.210s,
  submission1.432s, candidate.811s, access.564s, body-entry.395s.
  Selected tested borrowed plan; all13 final assembled workspace
  phases passed.
  Borrowed actual candidate binding slices, collect original
  read/write lease pairs during state validation; reuse for whole
  physical union, submission and armed-flight check. Common stable
  sort/dedup retains first exact owner and original identity/Write
  merge checks. All128 actual clean ABBA real1K/2K/8K/16K cap64
  complete; TTFT-.823/-.491/-.391/-.242%, rate+.426/+.538/
  +.311/+.385%, small positive averages with some sample overlap.
  Same forward dispatches;58/64 matched output sequences,48/48
  through8K; Long6/8+4/8, unchanged A/A3/8, B/B6/8.
  Candidate48/48 complete state/readout digests and760/760 ordered
  calls/16/16 outputs match retained accepted fa45f8cf witnesses;
  same arrival-order sensitivity remains. Two physical339-lap
  waves boundary6.387/6.366s vs old7.059s normal; gaps9.221/
  9.372s vs9.980s, different diagnostic instrumentation/physical
  record counts, same397642 forward. Access construction .214/
  .258s. Workspace allocation1.286/.959s, union .501/.568s,
  call/state .306/.306s; ledger submit1.132/1.554s, index
  .218/.269s. All physical owners retired, all13 final assembled
  workspace phases passed. Selected. Compact canonical ledger
  index follow-up: sorted contiguous original positions, owned
  event access vector, single live lease lookup plus original
  backing/fence check; standard HashMap identity lookups, cold
  close compacts unused metadata. No changed device capacity or
  namespace/identity/init/pin/fault/publication semantics. Actual
  clean ABBA2B C8 R64/page128/context18432 cap64 all128 complete;
  TTFT-.023/-.718/-1.357/-1.376%, rate+.801/+.982/+1.580/+1.643%;
  both B rates beat both A, same work. 55/64 paired output IDs
  exact (all48 through8K), Long A/A5/8; final-source48/48 state
  and760/760 actual ordered calls/16/16 outputs exact to retained
  0a08902a witness; same five lanes change with reversed order.
  Cold close-only refinement physically qualified, not measured
  HTTP binary. Profile normal/reverse339 laps: boundary5.716/
  5.308s, gaps8.543/8.389s; prior normal6.387/9.221s. Index
  .00595/.00702s, ledger.5686/.6781s, prior normal.2175/1.1316s.
  Actual residual allocation1.388/1.055s, union.393/.449s.
  Separate diagnostics, unchanged math/dispatches; all13 assembled
  workspace phases passed (9+4 deadline recovery, unchanged source).
  Selected. Follow-up allocation split on actual2B C8 Long339
  laps: mandatory.246s, GDN reserve/check1.057s (81.1%).
  Retain one already-priced81986048B original full arena after
  successful original physical reservation only with conservative
  full root/mandatory width/GDN/feedback cold fit. No extra cold
  allocation or upper; exact active subviews, unchanged tile
  selection and original Write pin/alias/fault/completion.
  Clean ABBA real1K/2K/8K/16K all128 complete, same work,
  TTFT-.200/+.475/-.991/-1.428%, rate+.089/-.189/+1.048/+1.470%;
  both B beat both A at8K/16K, small Standard cost/overlap.
  57/64 matched IDs, Long control A/A4/8; final48/48 state
  and760/760 ordered calls/16/16 outputs exact to accepted
  426cf95f, same reversal variation. New normal/reverse339
  laps reuse260/261 and261/261 GDN requests, original active
  extents, optional.000661/.000574s. Boundary5.138/5.126s,
  gaps7.984/8.067s vs prior normal5.716/8.543s, separate traces
  and some shifted actor processing. Tight14256MiB actual
  Standard8 complete/512 outputs/91501 dispatches, retention
  disabled, four-member tile preserved. All13 gate phases and
  all physical retirements pass. Selected. Next actual private
  candidate preparation and remaining boundary costs; separate
  deferred allocator/retirement before any further mandatory
  scratch reuse. No arbitrary persistent cache, aliased raw
  handles as independent leases, changed full root capacity,
  escaped output reuse or relaxed fault/ownership checks.
  [Arena results](evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-retain-the-already-priced-packed-gdn-arena-10-dec).
  [Ledger results](evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-compact-canonical-resident-and-device-ledger-indexing-10-dec).
  [Results](evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-reuse-borrowed-state-accesses-throughout-hip-cohort-preparation-10-dec).
  [Results](evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-borrowed-cohort-validation-and-one-physical-union-proof-10-dec).
  [Detailed staging/boundary follow-up](evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-staging-fences-and-coalesced-serial-tables-10-dec).
  Make X2-08/09 a co-priority with X2-07 attention scaling.
  HIP vendor compute/server.rs graph_prepare/begin_capture
  explicitly reject an active prepared native cache; do not
  remove guard or infer support. First localize CPU-side
  command construction/queue, prepared-provider launch and
  page table validation/guards (trace gaps alone not enough).
  Reuse original graph/capture ownership and compact feedback;
  prove actual HIP prepared-stream/provider legality, stable
  allocations and page-table/packet updates outside capture,
  retained original page guards until completion, no capture
  memory nodes or changing pointers. Start stable compact
  decode or repeated fixed-shape body, not whole ragged graph;
  measure meaningful 2K/8K/16K and sustained output with
  exact ordered-call state/ownership and failure/fallback.
  Retain prelaunch fallback and physical completion/fencing.
  Older exact CUDA full-logit width replay only small positive
  on short workloads; reuse the compact/current capture mechanism
  and measure actual realistic prefill and sustained decode, including
  8K/16K where admitted. Capture/provider legality unchanged.
- [ ] X2-09 — Trace mixed-arrival scheduling, split-wave eligibility
  Follow-up user accepts tested bounded idle-ingress fill trade-off.
  ABBA112 waves/2488 requests; 2B C32 Micro pooled +9.2%, 0.8B
  C16 +11.1%, C32 +14.9%, C64 +2.2%; wide-server singleton
  +3.70/+2.77ms TTFT, sequential route unaffected. 0.8B Short C8
  loss5.2% with output variation. Reanalysis1201 matching observable
  frontier/width histories exact all IDs/hashes/usage/finish,43 new
  histories not compared; pre-existing A shape variation independent.
  Additional 27B actual86GiB/context512/active64 A/B Micro C1/8/64
  all146 exact, unchanged dispatch/widths, both retire; smoke, no
  new speed claim. Restored exact measured source, all13 workspace
  phases passed. Keep arbitrary-width/mixed-phase/refill and
  shape-invariant numerics open.
  Fresh actual C32/C64 fragmented 28/32 groups vs8; aligned C32
  still slower in device trace. Historical initial-fill rejection
  superseded by the follow-up user decision above. Localize
  first arithmetic divergence across shape/frontier, then arbitrary
  real-width tile masks and work-conserving token/time-budget refill.
  See linked architecture plan; no additional wait on live decode.
  and post-commit output waiting. Corrected2B C32 Micro ABBA
  actually commits four full C32 steps per run plus smaller widths;
  measure initial fill and refill, not offered concurrency alone.
  Revisit shared eager delivery if
  current HIP trace confirms the boundary; CUDA-specific old trial
  remains incomplete (compiler exhaustion fixed after the trial).
  X2-03: offered6 active3 max2 yields53.811tok/s vs active2 max2
  70.210tok/s (same2B SDK workload); actual singleton survivors,
  not B3. Investigate pair-fill/refill fairness before more complex
  width-specific kernels.
  Revisit actual mixed-arrival/ordered shape and eager-delivery
  residuals with Everyday/Standard/Extended and sustained output.
  Old short-only mixed prefill regrouping and CUDA shared-pair/
  rotary evidence remains scoped; use current trace, no forced
  grouping or new wait on live decode.
- [ ] X2-10 — Genuine independently admitted transfer buffers/pages
  and copy/consumer streams; larger authenticated16/32/64MiB pages
  for actual memory-constrained workloads, reuse retirement ring.
  X2 can exercise a constrained *admitted* envelope on cached models.
  Do not force streaming into a fully resident serving default or
  revive the measured-losing one-page same-stream ring.
- [ ] X2-11 — Context/output eligibility and liveness pricing:
  11 Dec workload extension: regular Long30720:512/30720:1024
  (context32768/33792); Extended61440:1024/61440:16384
  (65536/80896). Actual prepared extents31320/31832/62507/77839.
  Include natural-text tolerance and verify input+cap. Preserve
  original non-medium prompt populations. Corpus/tooling preparation
  is not runtime support. Qualify longer generation, source-valid
  geometry, liveness/state/ownership and bounded observations;
  natural EOS remains mandatory.
  All three cached original source configs advertise262144 positions,
  not execution eligibility. Shared guards: model-qwen35 plan/forward.rs
  FORWARD_SOURCE_MAX_CONTEXT, engine router/dispatch.rs MAX_CONTEXT_TOKENS
  and MAX_TOKEN_OBSERVATIONS/MAX_OUTPUT_TOKENS, qwen_source validate_base,
  source_attention rows.rs/members.rs and resident text_execution/layout.rs.
  Check actual geometry/offset/extent, rotary, page/score workspace, full
  root/host/device admission and bounded token observations before changing
  limits. No blanket constant lift or 64K timing claim.
  First actual2B C1 Long32 native/vLLM24GiB/context32768 matched
  input30714, output507/512 (cap512), TTFT16.887/12.542s,
  tok/s15.4113/7.8447, one complete pair and clean retirement.
  Native R512/page128,411618 dispatches, actual model upper8016382644B,
  host upper16272392988B. This is a real serving observation, not
  an independent full-state oracle, new capacity beyond32768 or C8 fit.
  [Fresh results](evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md).
  Complete baseline continuations before new optimization:0.8B C8
  and27B C1 missing comparators recovered except explicitly timed-out
  cells; actual0.8B C1 30720:512 complete. Both new small-model
  Medium grids use the actual shared prompt family. Do not replay
  completed cells solely for campaign-deadline failures.
  Numeric continuation final: all24 small-model shared Medium
  pairs (132 request pairs,220 fresh/44 reused completions).
  27B C8 context2560/75GiB native R64 all32 complete,
  both Short comparators complete; only1024:64/2048:64 vLLM
  missing (cold readiness119.811s, bounded campaign).
  Subsequent1024-output slice recovers both missing historical27B
  C8 vLLM cap64 arms: all16 complete, exact prompts/inputs/cap/
  configuration; both output512/512. TTFT29.774/17.774 and
  79.150/36.887s, native/vLLM rate10.2825/14.0526 and
  5.0782/8.9994. No normalization; both losses remain open.
  New27B shared full-cap Medium remains unmeasured.
  0.8B C8 30720:512 unrun. Complete remaining arms with
  actual matched settings after applicable capacity prerequisites.
  [Current numeric baseline](evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md).
  Fixed180s native response lifetime formerly blocked both
  0.8B C8 16384:256 and2B C8 30720:512 after actual admission.
  Implemented finite server-owned response_timeout_secs (default
  180s,max3600s) shared cold validation, ServerBuilder/ServeConfig,
  ServeOptions/client ServeBuilder, CLI canonical/legacy and
  ServeDoc/control settings. One absolute deadline before original
  semantic/embedding admission, foreground/background/realtime
  retained consumers; unchanged cancellation/charged retention,
  speech and socket progress bounds. Focused invalid-bound and
  actual original-receipt timeout/retirement regression pass,
  isolated serving phase pass. X2 candidate explicit540s: both
  previously blocked cells all16 complete, no refusals, native
  provider-bound IDs, clean retirement. 0.8B TTFT340.057/37.466s,
  normalized5.0863/31.4892*tok/s (1897/1940 actual).
  2B TTFT143.730/117.849s, normalized19.9762*/18.2731tok/s
  (3844/3763 actual). Original matched vLLM retained; no new
  inference optimization or changed capacity. All13 assembled
  workspace phases passed.
  Actual0.8B C8 prefill priority now stronger:9.08x TTFT at16K.
  Retain fixed default and no global deadline bypass.
  First sustained-output slice implemented: shared cold CLI/router
  serving cap1024, independent detailed observation cap512.
  Reject larger observed requests before queue/host admission
  (SemanticRequest and HTTP binding); no truncating observations.
  Original per-request conservative output/decoder charge unchanged
  for smaller requests and scales by actual requested cap. No
  1024-sized default trace allocation. Background replay event slots
  actual requested cap+8; preserve old128KiB metadata reservation
  and price additional events, original byte quota and preflighted
  terminal fallback retained. 1MiB wire limit and32MiB store quota
  unchanged. Actual0.8B/2B C1 context32768/24GiB cap1024,
  same native math, accepted R128 contiguous/R512 paged respectively,
  no admission refusals; 2B physical948 output, 0.8B825 output
  (natural EOS). Actual1024 observed requests refused before inference.
  Source-free original presenter stream/nonstream1024 terminal and
  observation-cap tests, serving suite pass. Actual30714 input both
  model pairs:2B TTFT16.846/12.518s, normalized19.7131*/8.4569
  tok/s (948/881 output), post-first31.635/104.155ms. 0.8B
  TTFT18.509/10.773s, rate8.7125/9.4126* (825/848 output),
  post-first92.451/93.294ms. One matched request/model, no
  repeatability or new numerical state claim. All4 complete,
  both1024 detailed-observation probes refuse before inference,
  all5 new server retirements including recovered27B. All13
  workspace phases pass after recovering the last4 on unchanged
  runtime source. Corrected stale optional HIP profile test's
  old513-output refusal to1025; actual X2 test passes. [Actual results](evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md#independent-text-generation-capacity-and-30k1k-qualification).
  For >1024 sustained outputs, continue independent generation and
  observation eligibility (do not raise MAX_TOKEN_OBSERVATIONS
  alongside the generation ceiling). Price actual requested
  generation/observation bounds, not a giant default preallocation.
  Review generated-token retention, token_metrics record capacity,
  Responses replay log reservations (the present128KiB historical
  metadata floor uses the unchanged512 observation ceiling as its
  old-event baseline; decouple that accounting threshold or derive
  from actual event owners before any future observation-cap increase),
  the listener's
  IngressLimits output_bytes (currently1MiB per connection by
  default), protocol serialization, terminal fallback and bounded
  backpressure. Use explicit finite admitted wire/output capacity;
  preserve existing safety and no unbounded output trace. Client
  text-only support for16K outputs is not production support.
  Then qualify source-valid larger context geometry, physical
  state/rotary/addressing at32K/64K and real host/device fit.
  Concrete guard audit: core run_policy/router, model-qwen35
  plan/forward, GPU source_attention rows/members, resident
  text_execution/layout and HIP ordered_attention pack_scores,
  packed_value_words, page_geometry and valid. Generic resident
  position validation also has32768. Do not lift unrelated
  projection-width bounds or the independently qualified CUDA
  capture/forward bounds. Check actual page/address table extent
  (page128 C8/context65536 needs8192 K/V addresses), actual
  score/packed strides and integer launch ranges, physical fit.
  Validate rotary source trig across the32768 boundary, complete
  state/causality and withheld/following decode at actual new
  frontiers before enabling larger HIP context. The two Extended
  profiles require actual context extent62507/77839 (conservative
  65536/80896); no context truncation to match a limit.
  Recover30720:1024 and61440:1024 first on small models, then
  61440:16384 sustained generation, with exact actual input,
  reported output, deadline/ownership and numerical witnesses;
  extend other models/cohorts only where the actual plan fits.
  Reuse completed vLLM arms when identities/settings match.
  Context64K accepted (11 Dec): source/resident HIP V2 bound65536,
  transport65536 distinct from physical admission. Other source
  contracts/CUDA retain32768. Existing page-size and4096 member-
  address table bound unchanged, cold group fit/fallback retained.
  Actual2B contiguous64K under16GiB refused host18860204828B
  vs17179869184B. Paged host admission corrected to3x actual
  vector initialization plus unchanged4x full-root snapshot.
  Actual32K/64K R64/page128/24GiB/16GiB host both admit
  host15064433436/16703357724B, model7832492724/9459886772B.
  All42 domains exact at32768, actual17-token prefill, withheld
  decode preserves binding/state; repeated full logits exact
  through32786. Physical105.96s pass/clean retirement.
  Actual2B C1 Extended61440:1024 at65536/24GiB/16GiB, R512/page128,
  61433 input,1024/1024 output, TTFT56.284/37.112s,
  raw10.4004/4.4655tok/s, post-first41.219/187.876ms,
  826650 native dispatches. Model9643776692B host16703357724B.
  Both measured, no normalization; both servers retired.
  All13 assembled phases pass. Keep original passed physical
  boundary test in this checkpoint. Other model/width fit,
  independent high-position rotary/source reference remain open.
  User-authorized20GiB contiguous test exposed fixed native
  compiler host-domain equality to16GiB. Separate host-envelope
  work should carry the actual declared process HOST allowance
  through original retained compiler lease and context checks,
  without changing production default or captured profile bounds.
  Source/canonical key/arbiter identity and physical budget
  validation must stay intact. Explicit original-source CLI host
  configuration remains to design if needed, not silent increase.
  Follow-up candidate implemented and physically tested: resident
  HIP source retains actual process HOST allowance on Context
  (minimum16GiB), detached compiler lease and reuse must match;
  captured/shared qualification policy unchanged. Actual20GiB
  test both contiguous/paged R64, context65536,24GiB device,
  real61445 prompt and following61446, all42 domain digests
  exact at32768/61445/61446, full terminal/decode logits exact,
  discard preserves state. Host upper19062612764/16703357724B,
  physical217.76s pass, clean owner retirement. Source/gpu phases
  passed, then all13 assembled phases pass on candidate40e730d8...;
  accepted host policy on context commit325ebe0b. No
  external host configuration or default increase. Subsequent
  explicit native host setting implemented: canonical --host-mib/
  serve.host_mib and HipSourceBudget::with_host_bytes, default16GiB,
  original native route/finite cap/observed ceiling/process arbiter
  checks; no unsupported backend or conflicting-domain override.
  Actual0.8B C1 61440:1024 --host-mib20480/24GiB/context65536
  R128 contiguous, input61433, both1024 outputs, TTFT63.471/33.147s,
  rate4.1919/4.7811, post-first176.739/176.957ms, native1136266
  dispatches, no refusals. Both measured, clean retirement.
  Host19062010652B/model7164447412B. Actual pair confirms
  prefill gap despite generation near parity. Explicit host
  all13 assembled workspace phases pass. Other model/cohort fits,16K output/
  wire/replay and independent high-position rotary oracle open.

  80K/16K native capacity accepted: native HIP V2 extent81920,
  transport81920/16384, other source/legacy/one-shot bounds retained;
  response_mib1..16 default1, original wire admission and separate
  body/store quota; replay event baseline independent of observation512.
  Actual2B R64/context81920/24GiB device/20GiB host, real77824 input,
  contiguous/paged host20471898908/17522819868B, all42 domains exact
  at65536/77824/77825, full terminal/following logits exact, withheld
  unchanged, physical304.43s pass/clean retirement. Source binding,
  HIP profile, original presenter16384 terminal and serving phase pass.
  Native real61440:16384 now completed C1/2B context81920/24GiB/
  20GiB host, R512/page128:61441 input,5446 actual output natural
  stop at full cap16384, TTFT55.619s/rate19.0697tok/s/post-first
  42.233ms,2527810 dispatches, no refusals/errors and clean retirement.
  Live oversized observation refusal; actual wire allowance16MiB
  supports this stream, not arbitrary retained/background output.
  Full physical output16384 not observed; actual native run plus
  positional state witness and source-free presenter bound are
  distinct. All13 assembled phases pass (11 plus recovered2).
  Recovered matched vLLM61441 input/5687 output natural stop,
  TTFT36.985s, raw4.9889tok/s, post-first193.976ms.
  Common5446 output: measured ZG19.0697, estimated vLLM4.981747,
  native3.8279x; TTFT+50.38%. Both owned lifetimes clean.
  Accepted a4f31139 synced. Retained replay
  independent bounded store quota remains, no unlimited log.
  Native long-generation mean chunk intervals41.278->43.120ms;
  existing full-prefix tokenizer decode is a later host-cost lead
  (Python binding diagnostic, no runtime attribution).
  Next real0.8B C8 8192:128 profile same frozen medium family and
  R64 contiguous actual route, native source performance priority;
  run-local ordinary-text SDK trace prepared in
  tmp/zg-08-prefill-attribution-20261211/profile.patch, uncompiled/
  unexecuted. Validate actual profile and trace before changing
  direct paging selector. Do not introduce new per-token tracing
  overhead or wider projection math just to obtain a comparison. Candidate
  SHA4c8fdc3c... qualified on acceptedfa84793c plus unrelated
  L5 docs-only d75eedd6. Other model/cohort fits and independent
  high-position source oracle open. Keep all-model vLLM goal.
  Actual0.8B C8 prefill attribution and direct-paged candidate
  complete physical and balanced serving qualification; see
  [current measured record](evidence/PERFORMANCE_HISTORY.md#11-dec--08b-c8-direct-paged-cohort-candidate).
  8192:128 TTFT81.114->14.985s, normalized pair speed4.693/4.814x,
  prior optimized vLLM1.378/1.383x. 8192:256 TTFT81.490->14.752s,
  normalized speed3.886/4.106x, prior vLLM1.175/1.236x.
  Smaller1K/2K still trail vLLM despite material gains.
  Same R64/page128 exact controlled8-lane states/readout, actual
  128-request ABBA and8 wire-ID probes clean. Paged producer
  observations None; existing wire token ID contract retained.
  Final assembled gate13/13 passed: original11 plus recovered
  portable-release/tooling on unchanged SHA75322ac7...;
  recovery891ead8d-b73f-4ab2-baeb-7317d5c3ef63 exit0/ack.
  Selected scoped candidate signed b3b6e196, synced X2; no repeated
  physical work. Actual selected0.8B 8192:128 C8 SDK reprofile
  complete: wave18.651s, last first-text14.754s, union12.532s,
  all1024 output, 220517 dispatches. Actual original27B C8
  2048:64 SDK trace complete: wave99.584s, last first-text77.916s,
  union76.450s, all512 output, 178977 dispatches. Generic QK/PV
 39.049s before last first text, largest matrix family21.772s.
  Both jobs exit0/ack, clean GPU/owners. See [actual attribution](evidence/PERFORMANCE_HISTORY.md#11-dec--selected-08b-and-27b-c8-physical-reprofiling).
- [x] X2-07: independently qualify and select original27B C8
  R64/page128 at context2560/75GiB device/16GiB host. All112-domain
  eight-lane differential and terminal/continuation exact through2002;
  withheld state preserved. Original1024:64/2048:64 ABBA64/64
  complete,4096 output, native pairs/repeats exact IDs/text.
  TTFT29.600->22.393s/78.725->42.099s, rate10.3308->12.50285/
  5.1002->8.48135, 89.0%/94.2% retained optimized vLLM throughput.
  All13 assembled gates and clean retirement pass. Narrow geometry
  predicate, existing cold fallback, no six-head multiquery expansion
  or new arithmetic. [Actual evidence](evidence/PERFORMANCE_HISTORY.md#11-dec--27b-c8-direct-paged-cohort).
- [x] X2-07: selected27B C8 Standard actual paged reprofile.
  Largest BF16 stock GEMM family22.012s/52.4% of elapsed
  through last first text. Select common exact WGM4 stock
  alternative for five authentic N512 shapes; unchanged down
  projection and smaller/other geometries. All32 state/readout
  checkpoints exact; all13 assembled phases pass; Everyday
  pair and Standard ABBA48/48 complete,3072 output, exact IDs/text.
  Standard median42.052->41.097s TTFT,8.4969->8.6305tok/s,
  95.9% retained vLLM throughput. Clean retirement.
  [Actual evidence](evidence/PERFORMANCE_HISTORY.md#11-dec--selected-27b-paged-prefill-attribution-and-stock-equivalent-projection-screen).
- [x] X2-07: actual selected small-model Medium attribution;
  0.8B stock projections account for ~61% of traced1K:256
  elapsed at C1/C8. Exact shared native K128 decode projection
  extension for seven shapes/all56 width cells, original cyclic
  K order and dense head. Singleton and ragged2/4/8 pass, all32
  paged checkpoints exact through8178; unchanged admission.
  All13 assembled phases pass. Actual ABBA120/120 complete,
  eight clean lifetimes, C1 1K/2K +28.5%/+23.5%, C8 1K/2K/8K
  normalized +25.2%/+21.8%/+2.3%; 2K/8K C8 beat retained vLLM
  on throughput/TTFT/observed generation cost. C1 1K TTFT
  slower second repetition retained; concurrent 1K/8K output
  differences retained, fixed-call exact not schedule-invariant.
  Post-change SDK same output populations show device union
  4.210->3.187s C1/8.148->6.318s C8. No new padding/27B math.
  [Evidence](evidence/PERFORMANCE_HISTORY.md#11-dec--small-model-medium-attribution-and-exact-native-decode-projections).
- [x] X2-07: exact native compact singleton attention for
  four-query shared-head tile, one row, history>=128, original
  ordered score/probability/PV lowering; no new allocation.
  Actual 0.8B/2B contiguous R128 all32 state/logit checkpoints
  exact, withheld decode and existing physical operator suite pass.
  All13 assembled phases pass; ABBA/guard52/52 exact text and
  six clean lifetimes. C1 1K/2K/8K throughput +14.5%/+21.9%/+34.5%;
  generation cost -13.0%/-21.4%/-45.3%; 8K TTFT regression retained.
  C8 2K guard unchanged. Same-population1K device union3.187->2.757s.
  Fresh optimized vLLM17/17, two clean lifetimes: equal-output
  C1 95.7%/111.5%/143.4%, C8 2K103.0%; C1 TTFT still loses.
  [Evidence](evidence/PERFORMANCE_HISTORY.md#11-dec--native-compact-singleton-attention).
- [x] Exact shared cached GDN coefficient arithmetic: native finite IEEE
  lowering shared with prefill, original exceptional portable fallback,
  exp, rounding and two-stage boundary unchanged. All128 fixed-state/
  readout checkpoints, physical coefficient suite and all13 gates pass.
  Native132/132,21415 outputs,16 clean lifetimes; 0.8B C1 repeatable
  +4.9%, C8 pair+3.0%; 2B C1 pairs+1.7%/+1.5%, C8 Standard+0.8%,
  C8 1K mixed; 27B Standard pair neutral. Retained vLLM ratios and
  TTFT/output variations preserved. [Evidence](evidence/PERFORMANCE_HISTORY.md#11-dec--shared-exact-cached-gdn-coefficient-arithmetic).
- [x] X2-07: selected GDN residual profile on all three actual
  small-model 1K cells: 0.8B C1 cached log-shift181.192->22.859ms,
  GPU union2.757->2.598s; C8 both models selected routes pass.
  0.8B C1 prefill0.247s with0.186s active. Original0.8B R256
  contiguous exact-reference64 singleton qualification all32 state/
  readout checkpoints exact, no page eligibility expansion.
  All13 gates pass; 42/42 native requests,6968 output, six clean
  lifetimes; TTFT -19.3/-18.4/-12.3% in 1K/2K/8K ABBA,
  -10.2% in actual16K single pair; rate +1.3/3.2/7.2/6.7%.
  Generation cost stable, host/weight/state unchanged, +43.4MiB
  workspace; retained vLLM throughput ahead on all four,
  singleton TTFT still behind. [Evidence](evidence/PERFORMANCE_HISTORY.md#11-dec--original-08b-exact-r256-singleton-prefill).
- [x] X2-07: shared exact compact contiguous packed-Q writer;
  reuse paged four-score branch, alignment/ragged fallback,
  no new scratch or selector. All36 operator cells and status,
  all60 actual state/readout checkpoints, all13 assembled gates.
  0.8B R256 1K/2K/8K/16K ABBA TTFT -1.66/-2.00/-5.71/-7.52%,
  +0.28/+0.57/+3.25/+5.07% rate; 27B singleton guard neutral.
  Native52/52,8412 output, six clean lifetimes, exact paired
  text/counts; unchanged dispatch/admission. Four small-model
  throughput cells ahead of retained vLLM, TTFT still behind.
  [Evidence](evidence/PERFORMANCE_HISTORY.md#11-dec--shared-exact-contiguous-packed-qk-score-writer).
- [x] X2-07: exact wider contiguous temporal PV (D4 only
  complete temporal batch>=16; D2 tail), shared ordered full-tile
  sum and wave-local probability transpose. All18 PV screen
  cells/status,156 actual contiguous/paged state/readout checks,
  all13 workspace phases. 0.8B C1 1K/2K/8K/16K ABBA
  TTFT +0.49/-0.83/-4.68/-4.99%, rate+0.42/+0.21/+2.70/+3.51%;
  2B C8 1K neutral/8K pair+0.71%,27B C1 Standard guard neutral.
  Native82/82,12670 outputs, eight clean lifetimes, exact matched
  text/counts, no new scratch/dispatch/admission. Retained vLLM
  0.8B C1 throughput ahead all four; 2B C8 1K and27B C1 Standard
  still behind; TTFT remains open.
  [Evidence](evidence/PERFORMANCE_HISTORY.md#11-dec--wider-contiguous-temporal-pv-and-exact-probability-preparation).
- [x] X2-07: original0.8B exact R512 contiguous singleton
  capacity, common reference64 IDs at512, unchanged2B/27B
  and page eligibility.18 stock shape/width cells screened,
  R1024 diagnostic only;44 actual state/readout checks exact,
  all13 gates. Native ABBA48/48,8156 outputs, four clean
  lifetimes, exact text/counts. TTFT -5.82/+2.00/-3.54/-2.75%
  1K/2K/8K/16K, rate+0.58/+0.20/+1.77/+1.19%, +86.9MiB
  workspace. 2K TTFT and Long generation proxy losses retained.
  Actual SDK8K total stock BBS0.359->0.288s, prefill device
  union1.492->1.452s, dispatch113117->106931. Narrow512x1024
  stock fallback0.0357s/1536 calls. Retained vLLM8K all three
  axes win, other C1 TTFT still behind.
  [Evidence](evidence/PERFORMANCE_HISTORY.md#11-dec--original-08b-exact-r512-contiguous-prefill).
- [x] X2-07: exact R512 tail/narrow projection recovery,
  six existing reference64 shapes through512 and narrow512x1024
  native through512 only for reference64.120 stock/12 narrow
  operator cells exact,44 retained actual state/readout checks,
  all13 gates. Native48/48,8156 output, exact matched/repeat
  text/counts, unchanged admission. ABBA TTFT
  -2.84/-9.92/-2.08/-1.26% at1K/2K/8K/16K,
  +0.36/+1.93/+1.10/+1.04% rate. Previous2K regression
  recovered. Fresh vLLM12/12,2035 output; all five lifetimes
  clean. Equal-output ratios1.017/1.221/1.749/1.816,
  8K all three observed axes win; other singleton TTFT gaps.
  Actual SDK8K stock BBS0.288->0.252s,1536 fallback calls
  removed, dispatch106931->105395, first text1.683->1.636s.
  [Evidence](evidence/PERFORMANCE_HISTORY.md#11-dec--exact-r512-terminal-and-narrow-projection-recovery).
- [x] [29 Dec X2-07 2B C8 feedback](../../docs/CURRENT_BASELINE.md#2b-c8-bf16-on-x2):
  32/32 per arm, four 1K/2K waves. Native trailed vLLM in raw tok/s
  throughout; only 2048:128 passed the output-length guard. Both native
  launches agreed on counts and stops but differed on two 1K:128 texts.
- [x] [Recover gfx1151 catalogue selection](../../docs/CURRENT_BASELINE.md#catalogue-recovery):
  the rebuilt 7.2.4 moved explicit strided solutions and disabled the
  optimized BF16/FP32 paths. Bind IDs to exact closures. All 5,675 IDs
  matched control, 23–42% higher throughput. On 1024:256 the earlier
  143,227 dispatches returned, down from 202,079. Ordinary repeat
  +13–28%, ahead of the earlier vLLM rate only at 2048:128. Exact
  singleton, mixed C2/4/8, Reference64 and cold cancellation passed.
- [x] [Unpadded HIP decode](../../docs/CURRENT_BASELINE.md#unpadded-decode):
  real 3/5/6/7 lanes, power-of-two prefill and configured ceilings unchanged.
  Seven-lane median commit spacing ~67 → 26 ms at 1024:256. All four
  raw C8 rates ahead of vLLM in both orders; Auto length guard 3/8,
  explicit Reference64 7/8 comparisons. No default arithmetic change.
  All 4,640 Reference64 IDs matched the old binary. X2 mixed widths 2–8,
  cancellation, prefix and pressure checks passed, as did 48 engine and
  7 GPU host tests and the benchmark self-test.
- [ ] After the [implementation pass](#qwen-execution-matrix), extend
  the [matched workload grid](../../../tools/serve-workloads/README.md)
  across Qwen3.5 0.8B and 2B, Qwen3.8 27B and Qwen4 35B-A3B at C1/C8,
  including longer contexts. [Current comparison](../../docs/CURRENT_BASELINE.md#four-model-comparison-scope)
  on `b8f6db0e`: all 13 workspace phases passed across capped runs.
  Both small models measured C1 and C8 through 16K. 0.8B C8 beat
  vLLM on all five length-comparable cells, including 8K:128 (+52%)
  and Long (+26%). Both C8 Long first-text results trailed; 2B Long
  missed the length guard. 27B 1K C1 lost 1.43 s, 1.33 s before
  first text. At 1K C8, 27B delivered 17.97 vs 18.41 tok/s against
  optimized vLLM with a 4,096-token batch ceiling. All 1,024 output
  tokens per arm; first text lost 3.35 s. At 27B C1, Standard:128
  took 40.38/38.38 s and 8K:64 took 50.56/42.10 s with identical
  text at 8K. First-text deficits 2.54/9.73 s despite lower native
  post-first cost. Native 8K:128 finished; no vLLM completion under
  the process limit. Standard C8:64 lost 4.1% in throughput. At
  Long C1:32 native finished; vLLM exceeded readiness. Track larger
  contexts and original and quantized sources separately.
  Qwen4 split Q4 and Q8 matched all eight output IDs in a 512-input
  private CPU diagnostic. No GPU comparison. Bind and qualify the
  original BF16 SafeTensors separately from the split GGUF route.
  Installed vLLM 0.33.0 registers Qwen4Exp, not the actual Qwen4Moe
  architecture. Establish matching provider support before comparison.
- [x] [Force the 2B 1K 4+2 prefill split](../../docs/CURRENT_BASELINE.md#unpadded-decode):
  both swaps exact at 960, then 35–36/42 Auto domains changed only on
  width switchers at 1,024. Request 7 flipped at output index 2 with all
  eight still active. Original repeat and Reference64 controls exact;
  pool and device released. Preserve the explicit arithmetic distinction.
- [ ] X2-07 after implementation: investigate 2B C8 1K first-text and 27B C8
  Standard deficits; reprofile and choose largest
  credible exact shared improvement, including packed QK/host
  submission and larger-model projection. Keep remaining0.8B
  singleton TTFT and context-scaling costs tracked. R1024
  screen only; don't widen on isolated operators. Complete
  older archival reading before further hot-path math/eligibility.
  Remaining Medium caps, larger admitted Long/Extended and
  all-model prefill/decode/submission remain open.
  All-model objective remains open; no aggregate exemption.
  Current source/context80K for HIP V2, serving text output16384, detailed
  observations512. The context limit remains a real implementation
  bound. Actual32K-scale input needs
  explicit output headroom and source-valid capacity; a short prompt in
  a32K-configured model is not a32K-input test. Host-only exact fit,
  small-model64K/128K where source positional/state contracts allow,
  then27B/large cohorts where they fit. Bounded retained observations
  and backpressure for longer generation; avoid unreachable duplicate
  root/phase reservations. Long-context numerical oracle distinct
  from admitted execution. Defer only the specific non-fitting cells.
- [ ] X2-12 — Retained authentic row merge, narrow prefill/attention/GDN
  and other useful dormant primitives on changed shapes/layouts.
  Review the [10 Dec real-workload audit](evidence/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
  for earlier short-only dispatch candidates (recurrent private
  state, coalesced/certified projection status, prepacked input,
  RMS cascade/tail, GDN subtotals, projection siblings). Inspect
  remaining actual hot consumers; many native paths are superseded.
  Retest on meaningful changed shape/layout or amortization at
  real context/output, not arbitrary Micro superiority. Fix real
  arithmetic differences (including cyclic relocation) before selection.
- [ ] X2-13 — Source-trained MTP and target-authoritative speculation
  where already approved cached source provides the trained tensors;
  verify target/rollback/grammar/state/quality before speed claims.
  No new source acquisition or broad model-family detour. If required
  inputs are absent, use the separate input-deferred row below.

**Deferred — after X2-local work, resume when the named condition holds**

- [ ] Host-01 — NVIDIA-specific eager-delivery reproduction, compact
  CUDA graph replay, larger prefill/cohorts, streaming pages and
  meaningful dormant CUDA primitive retries. Resume on an approved
  compatible NVIDIA execution host with enough actual capacity for
  the cell. Existing RTX3060-class small-model evidence remains valid;
  use a suitable existing execution host when permitted, not a new
  hardware purchase by default. Unequal-frontier CUDA prefill requires
  fixing real per-lane state/position mismatch before timing.
- [ ] Host-02 — Fully resident27B CUDA and larger-model/long-context/
  high-cohort cells which fail *actual* X2 fit. Resume when an approved
  host has enough allocatable device/host memory and compatible runtime
  for weights, state, scratch and context including headroom. Derive
  required capacity from the exact live plan, not a guessed VRAM SKU.
  Do not defer fit-capable X2 cells or treat higher logical caps as
  evidence of hardware insufficiency. Remaining high RTC/IO worker
  counts blocked by real X2 RAM/core availability belong here too.
- [ ] Host-03 — Cross-architecture AMD, NVIDIA and Vulkan performance
  qualification not represented by X2 gfx1151; discrete transfer
  bandwidth/overlap, different occupancy/driver behavior, multi-GPU
  and separate-memory transport where relevant. Resume on a suitable
  permitted physical target; X2 RADV can exercise its own Vulkan
  scope later in the established backend order, not substitute for
  another target. Desktop/other platform parity stays in owning plan.
- [ ] Inputs-01 — Separately input/contract-blocked: independent27B CUDA
  numerical oracle, missing populated-context/reference artifacts,
  other model/MTP inputs or provider versions as applicable. Resume
  when approved exact source/reference or a qualified successor is
  available. A more capable host alone is not a fix; don't silently
  substitute source, skip quality, or acquire new weights.
- [ ] Conditional-01 — Historically completed measured losers/neutral
  selectors (including one-page runahead, broad two-tile prefill,
  alternate stock solution, occupancy-limited fusion and historical
  CUDA variants) remain revisitable on materially new geometry,
  consumer, provider or implementation. See the [prior limits audit](evidence/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md#4-preserve-genuine-negatives-retest-only-with-a-reason)
  and [10 Dec retest review](evidence/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md).
  A meaningful larger-context/output regime is a valid reason to reopen
  a short-only or unexercised-shape result; not a mandate to rerun
  identical losing tests.
  Already superseded infrastructure/refusal cases remain historical;
  reopen only if the current path reproduces them.

Use live fit and fresh observations at every execution boundary, not
this dated inventory as authorization. Existing 27B TTFT/decode and
Linux ROCm→CUDA→Vulkan roadmap remain; do not promote new capabilities
from estimates or postpone real X2 work while a future host is absent.




### 19 Nov 2026 — P12-C paged B1 in-flight cancellation accepted

- [x] Original0.8B paged ordinary CUDA now has a real post-enqueue/pre-Ready
  cancellation boundary using the existing qualification launch witness. Known
  cancellation requests cancellation on the original event, waits for physical
  status readback, retires queue/event ownership without initializing candidate
  Writes or constructing Ready, preserves committed root/all42 exactly, holds
  Vector/staging/page resources until completion, returns pool occupancy exactly,
  permits a valid replay and shuts down cleanly. Physical marker reports396
  submitted handles and final RTX306037MiB.
- [x] Deliberately dropping the same submitted future exercises the unchanged
  fail-safe `ResidentSubmission::drop`: root binding remains unchanged, service
  fences, one event stays pending,396 submitted handles plus source completion
  owners are retained in process-lifetime quarantine, and hybrid pool backing is
  not reusable. No recovery is claimed.
- [x] Focused feature `cargo check` passes with required kache/jobs settings.
  Two strict-Clippy invocations were externally SIGKILLed without a lint result and
  remain incomplete. Likewise two initial physical executions were externally
  SIGKILLed before terminal semantics. The direct known-completion physical run and
  final heartbeat-assisted unknown-completion physical run both exit0; heartbeat is
  transport plumbing only, not a correctness requirement. No high-level paged
  selector/default, native B2/B4/B8 transport, prefix reuse or overlap is selected.

### 19 Nov 2026 — explicit high-level paged selector accepted

- [x] Added public `QwenCudaStatePolicy::{Contiguous,Paged}` plus
  `ModelLoadRequest::QwenCudaWithStatePolicy`. **Historical19 Nov behavior** kept
  `ModelLoadRequest::QwenCuda` hard-bound to Contiguous; this is superseded by the21 Nov
  generic smart-config layer, where the explicit state policy supplies a user value for
  one knob. The request maps to the already accepted low-level
  `CudaSourceStatePolicy` only at the Qwen CUDA registration seam.
- [x] Existing fail-closed paged policy validation remains authoritative before
  source IO for positive page/append extents and context bounds. The original
  B1-only restriction is now lifted because native rows4/8 use the same Hybrid
  owner; legacy QwenCuda still remains Contiguous. Unit coverage proves invalid
  explicit paged policy refuses and valid B1/native-row policy advances to
  source-identity validation.
- [x] Focused selector tests pass 2/2; strict `qwen35-cuda` Clippy and
  `qwen35-cuda-serving` composition check pass with required kache/jobs settings.
  No new numerical/state/ownership primitive or physical claim was introduced by
  the selector itself; native B2/B4/B8 transport and SDK acceptance are recorded
  immediately below.

### 19 Nov 2026 — native paged cohort transport implementation checkpoint

- [x] Native source cohorts now reuse the shared `OrdinaryCandidateState` for both
  Contiguous and Hybrid state. Per lane, Hybrid gathers committed paged KV into
  admitted staging, runs the unchanged native cohort body with `KvInPlace`, scatters
  appended rows under the same original submission, exposes only Vector/fresh-COW
  Writes to Ready, then converts to canonical paged Domains after physical
  completion. Existing cohort/root publication authority is unchanged.
- [x] Preserved the useful optimized Contiguous B8 private-KV primitive. It is used
  only for `StateBindingMode::Distinct`; paged `KvInPlace` takes the simple existing
  per-lane KV append path while all other compatible B8 work stays physically
  batched. No second paged cohort engine or model-specific page primitive was added.
- [x] Production qwen35-cuda check, focused selector/policy tests, strict CUDA
  clippy and qwen35-cuda-serving composition check pass. The single compact
  original0.8B Contiguous-vs-Paged B2/B4/B8 prefill+cached-decode cell is now
  terminal-green: exit0 in306.84s, token/max bits and all42 exact, clean shutdown.
  Two earlier external-SIGKILL attempts remain incomplete only.
- [x] Public SDK integration is terminal-green without a new fixture corpus:
  `fabric_sdk` loads Contiguous then explicit Paged/native_rows8, offers8 concurrent
  4-token page-boundary requests with2 output tokens, observes native cohort width8
  on both, returns identical token IDs and shuts down cleanly. Marker
  `P12_SOURCE_PAGED_SDK_PASS ... contiguous_cohorts={8} paged_cohorts={8}
  tokens=exact final_shutdown=true`; exit0 in340.78s.
- [x] Public HTTP integration is terminal-green under the explicit child-private-net
  wrapper accepted by harness `4688cba`: the same8 concurrent4-token/2-output
  workload observes native cohort width8 for both Contiguous/Paged, exact token IDs
  and clean shutdown. Marker `P12_SOURCE_PAGED_HTTP_PASS ...
  contiguous_cohorts={8} paged_cohorts={8} tokens=exact final_shutdown=true`;
  exit0 in358.07s. Strict `fabric_sdk` test-target Clippy passes. No fresh
  matched-vLLM result is claimed: no local vLLM executable/module is available and
  the retained C8 workload is not identical to this SDK/HTTP cell.
- [x] Full-gate composition exposed one generic feature-boundary bug rather than a
  model bug: `HybridStateInventoryPlan` compiles under production `cuda-native`, so
  `ResidentPlaneLayout` must be imported there too. The import cfg now includes
  `cuda-native`, while `BTreeMap`/`BufferLeaseId` remain CUBLAS-only. Targeted
  production `cuda-native` check passes. A warmed full `scripts/check.sh` rerun
  progressed beyond that boundary and was externally SIGKILLed during the later
  ordinary-Qwen feature compile with no diagnostic; it remains incomplete.
- [x] Matched-vLLM feedback was attempted without installing anything. The exact
  pinned `f57d77f5...` layer store remains ~25GiB, but Podman no longer has a
  registered image index for that ID in this connector; after a temporary user+
  mount namespace clears the mount limitation, inspect returns `image not known`.
  The managed HF0.8B tree is still exact, so source is not the blocker. No layer
  reconstruction/re-registration or benchmark claim was made.
- [x] Complete-domain resident prefix fork primitive accepted. A fresh destination
  session validates same source/service/capacity/full domains, clones immutable
  domain ownership and publishes through its own validated replacement root;
  source-call wrappers require the same resident model. Original0.8B paged page4
  physically passes prefix3 fork + append1 COW versus replay with exact full logits/
  all42, independent root/session, immutable cached snapshot and clean shutdown in
 179.13s.
- [x] Model-neutral bounded prefix lookup/eviction is implemented in the engine.
  `2df8cbb3` supersedes the numeric placeholders: `PrefixCompatibility<K>`
  compares the original typed prepared-state key plus explicit sharing scope.
  `PrefixCache<U,T,K>` stores immutable `Arc` payloads under
  entry/weight caps, performs allocation-free greatest-exact-prefix lookup, prefers
  newest ties, refreshes duplicates and evicts FIFO. It cannot publish/restore state;
  backend validation remains authoritative. Two focused tests, strict engine Clippy
  and production `qwen35-cuda` composition check pass.
- [x] Explicit scoped worker integration is complete. `PrefixSharingScope` is a
  nonzero Copy authorization ID carried in `RequestLease`; existing Request literals
  and `request_text` remain unchanged/no-sharing, while `request_text_scoped` is the
  opt-in public SDK route. Generic restore runs immediately after session open and
  must report the executor's exact frontier; cache insertion occurs only after a
  committed state-only prompt publication. Qwen allocates the cache only for paged
  state and retains at most `active` snapshots / `active*context` semantic-token
  weight. Original0.8B page4/max_append64 prompt65 physically proves65 warm model
  tokens,1 same-scope hit,65 different-scope miss, identical generated ID and clean
  shutdown in172.98s (`P12_SOURCE_PAGED_PREFIX_CACHE_PASS`). First physical run
  correctly exposed cache-held snapshot owners blocking source retirement; executor
  retirement now clears the cache before resident shutdown.
- [x] Trusted HTTP scope injection is complete. `ServerBuilder::prefix_sharing_scope`
  captures one optional validated scope; request JSON/headers cannot choose it.
  `TextService` scoped admission defaults to fail closed and Runtime/Router opt in.
  The server capture path groups auth/metrics/scope/limits in one small immutable
  config rather than expanding the hot-call argument surface.7/7 server tests and
  strict serving Clippy pass. Original0.8B page4/max_append64 HTTP prompt65
  physically proves65 warm,1 same-scope hit,65 different-server-scope miss, exact
  output ID and clean shutdown in171.97s.
- [x] Bounded live-prefix retention and explicit stale-scope cache invalidation are
  accepted. `PrefixCache::invalidate_scope` returns `PrefixCacheEviction` entry/
  weight totals; Executor/Registry/Router/Runtime expose trusted
  `invalidate_prefix_scope`. This is a retained-cache purge, not cancellation:
  authorization owners must first stop/drain stale-scope admission, then invalidate.
  A server stop or different scope alone does not purge old entries. Qwen now bounds cache
  count at `2*active` and semantic weight at `active*context`. Original0.8B active1
  page4/max_append64 physically proves FIFO count pressure (newer prefix64 hit,
  oldest miss), purge2 entries/128 weight + invalidated-scope miss, then independent512-token
  weight pressure where prompt321 retains prefix320 for a1-token hit but evicts
  prefix256 so prompt257 fully replays. Final purge2/448, second purge0 and source
  shutdown clean in179.12s. This is retained-cache pressure.
- [x] Externally imposed finite resident page-pool pressure is physically accepted on
  original0.8B. A qualification-only RAII owner checks out real pages from the same
  pool; production gets only read-only diagnostics. With page4/max_append64 and a
  cached prefix64,192 pages are occupied and5952 external pages fill the6144-page
  pool. The cached1-token tail is refused prelaunch as Capacity with unchanged root;
  vector/staging candidates unwind exactly. After dropping pressure the same tail
  matches the baseline full logits bit-for-bit, and every allocated page is idle
  before clean shutdown in168.51s (`P12_SOURCE_PAGED_PREFIX_PAGE_PRESSURE_PASS`). One
  earlier external SIGTERM attempt is incomplete only. Qwen diagnostics expose
  current cache occupancy/bounds and paged-pool occupancy/max/page bytes; no
  cumulative pressure counters were added. This does not claim host/device OOM
  behavior.
- [x] Fresh review of the recent prefix/paging/scoped-serving lineage found no new
  ownership, cancellation, scope-isolation, alias or feature-boundary regression.
  It confirmed physical overlap cannot yet be claimed: the physical queue is
  single-active and resident completion remains readback-coupled on one pinned CUDA
  logical stream. Added/qualified the first prerequisite only: same-service
  `OwnedCudaQueue::fork_stream` + non-clone `OwnedCudaEvent`. Physical L5 test records
  events on primary and fresh secondary streams before either wait over disjoint8MiB
  writes; secondary is still pending at first query and both final readbacks are
  exact (`P12_CUDA_SECONDARY_STREAM_EVENT_PASS`). No scheduler/StateRoot/queue-width
  change follows.
- [x] Event-backed resident lifetime is now physically accepted. `ResidentCudaInFlight`
  owns one armed `ResidentSubmission` + same-service `OwnedCudaEvent`; known completion
  waits the event then reuses the original readback/validator before Ready, cancellation
  retires after the event without initializing writes, and unresolved drop keeps the
  existing completion-unknown fence/quarantine path. A dedicated weak completion owner
  is retained through unresolved quarantine (`quarantine_owner_delta=1`). Physical
  marker: `P12_CUDA_RESIDENT_INFLIGHT_EVENT_PASS ... queue_width_unchanged=true`.
- [x] Generic bounded multi-flight support is now physically accepted without changing
  production concurrency policy. `PhysicalQueue` stores a bounded active-ID set;
  `queue_for` deliberately remains active_capacity1 until model adoption.
  `PhysicalServiceBudget` now multiplexes one already-charged provider envelope across
  overlapping known flights: first marks Submitted, last known completion marks Ready,
  and unknown completion still fences the envelope/card. No duplicate alias policy was
  introduced; `DeviceEventLedger::submit` remains authoritative. Host contracts:
  queue6/6, physical-service5/5. Real CUDA bounded2 dual resident flights on distinct
  streams/outputs retire in reverse order with exact8MiB readback and reusable service
  (`P12_CUDA_RESIDENT_DUAL_FLIGHT_PASS`).
- [x] Current public Qwen/source B8 performance was rechecked on the existing SDK path
  instead of creating another benchmark fixture:8 concurrent original0.8B requests,
 48 prompt +3 output, one warm wave then one measured wave. Exact native B8 stayed
  green. Steady contiguous4888.231ms/4.910 output tok/s with mean token commits
 4523.086/4705.276/4886.792ms; paged5080.588ms/4.724 tok/s with commits
 4567.294/4818.167/5075.042ms. TTFT/prefill (~4.5s) is overwhelmingly dominant;
  contiguous decode intervals are ~182ms/B8 cohort and paged ~251/257ms. Historical
  eager-vLLM B8 remains72.20 output tok/s on47-50+3 but is not a fresh matched run.
  Revalidation corrected the initial root-cause hypothesis: active8/context512 stays
  fully resident. Exact bytes: roots2=1,652,990,965; roots18=2,076,877,813; B8 cohort
  reserve=51,210,272; greedy=11,904; fit cap=4,780,616,032 under provider
  4,831,838,208, with `resident_weights=true`. The actual generic-source bottleneck is
  stateful prefill serialization: projections/stateless RMS are shared across B8, while
  remaining operators run lane-by-lane. Decode already has cached GDN cohort lowering
  and single-token B4/B8 attention. The stateless-prefill cohort lowering for QK-RMS,
  gate/sigmoid, multiply and SiLU is now retained because it is localized and composes
  cleanly with the existing packed-row arena. Latest exact warm48+3 B8 feedback versus
  the retained no-extension baseline:4888.231→4696.591ms contiguous (~3.9%) and
 5080.588→4907.715ms paged (~3.4%). Old `native_cohort`
  initial execution is fixed B4/47x4 and qualification-gated, so do not route production
  through it as a shortcut.
- [x] Shared multi-token prefill attention is now retained. The existing B4 CUDA
  attention primitive gained an equal-row `new_ragged_rows` ABI with private K/V per
  lane; rows=1 remains the decode wrapper. Ordinary B4/B8 prefill selects it only for
  equal-row groups of four (B8=two B4 launches), with the existing lane path as fallback.
  Real warm48+3 B8 stayed exact but did not materially improve TTFT versus the retained
  stateless baseline:4696.591→4701.433ms contiguous and4907.715→5022.809ms paged.
  Therefore attention is not the dominant remaining prefill cost.
- [x] Shared multi-token GDN prefill is now selected for equal-row B4/B8 ordinary CUDA
  cohorts. `TextPrefillCohort { rows, lanes }` keeps physical sequence geometry in the
  generic GDN runtime; controls/cache/recurrent scratch scale by sequence count; packed
  recurrent gather/scatter uses cache-slot stride; width-scoped GDN scratch lives with
  `OrdinaryCudaCohortValues`. Canonical Conv/Recurrent roots still cross only typed
  `StateTransport` edges. The runtime word-copy primitive alone gets a2^21-word bound;
  the existing global1,000,000-word greedy/reduction/readiness cap is unchanged.
  Exact warm48+3 B8 under the default unoptimized test profile: contiguous
 4701.433→1007.301ms, paged5022.809→1160.106ms; TTFT4341.373→616.681ms /
 4503.152→649.944ms. That profile is correctness/relative-debug feedback only. The
  same commit/test rebuilt non-LTO/opt1/codegen64 completed at183.932ms/130.483 output
  tok/s contiguous and242.488ms/98.974 paged, with mean commits133.297/158.866/183.617
  and153.943/198.058/241.371ms respectively. Exact tokens/native B8 are unchanged.
  Current contiguous short-wave serving already exceeds retained historical ZG76.77
  and eager-vLLM72.20 tok/s; do not spend decode work against debug timing. Use the
  matched optimized profile for future performance feedback.
- [x] Continuous active-slot refill/regroup is now exercised through the public SDK. A
  width8 model legally reducing to B4 exposed that `OrdinaryCudaCohortValues` retained
  only a B8 GDN ABI layout: B4 `PackedBa` was16384B but the compiled ABI expected32768B.
  Retain B4 and B8 `GdnRuntimeWorkspaceLayout` descriptors on width8 while allocating
  scratch only once at the maximum width; active GDN plans select the exact band layout,
  so no per-token allocation or model policy enters the primitive. Direct four-request
  width8/B4 serving passed with `{4}` on every token. A warmed4-short+4-survivor+4-queued
  refill run produced `{4,8}` on every survivor and queued row, proving
  B8→B4→refill/prefill→B8 regrouping. Opt1/codegen64/non-LTO goodput: contiguous
  380.379ms/178.769 output tok/s, paged498.212ms/136.488 tok/s for68 generated tokens.
  The temporary probe was removed.
- [x] The first optimized paged-gap slice removes avoidable host allocation/H2D from the
  shared paged transport rather than adding a model-specific kernel. KV gather and fresh
  COW/page materialization previously allocated host-zero vectors and uploaded complete
  staging/page extents before device copies. They now reuse the existing pinned runtime
  word-zero kernel, chunked at its admitted2^21-word bound; `zero_dispatches` and Hybrid
  scatter accounting now expose that physical work truthfully. Root/COW/Ready/publication
  semantics and default Contiguous policy are unchanged. On the same matched non-LTO/
  opt1/codegen648x48+3 public-SDK cell, exact native B8 passes at184.409ms/130.145 output
  tok/s contiguous and205.724ms/116.661 paged, versus the retained pre-change
 183.932ms/130.483 and242.488ms/98.974. Mean first-token commit is133.988ms contiguous
  versus133.531ms paged in this run, removing the prior paged TTFT penalty for this cell.
  Strict `zerogravity-gpu` CUDA Clippy passes. A focused low-level
  `physical_paged_kv_` attempt was externally SIGKILLed while compiling before any test
  payload; a later exact-source SDK confirmation was likewise externally SIGKILLed after
  compilation and test entry, with no Rust/CUDA diagnostic. Both left no process/VRAM
  residue and remain incomplete infrastructure evidence; the terminal-green measurement
  above predates only the dispatch-count accounting correction, not the compute/zero path.
  Fresh current vLLM remains unavailable (no executable/module; pinned Podman image still
  `image not known`), so no new vLLM claim is made.
- [x] The next paged-gap slice removes the dominant per-page gather launch amplification
  with one reusable source-neutral CUDA primitive. `RuntimePagedPairGather` uses the
  existing 32-pointer pinned-kernel ceiling as15 key/value page pairs plus two full
  destination planes; page count, active words and destination offset are runtime
  scalars, and longer prefixes chunk through the same ABI rather than compiling
  shape-specific kernels. Unused fixed ABI page parameters alias an already retained
  source page but are unreachable under the checked page-count scalar. Page-table/root/
  COW/access authority remains in the existing owner. With page_tokens4, the48-token
  workload has12 pages/plane and therefore replaces24 copy launches per KV domain with
  one paired gather launch; device-zero staging remains unchanged.
  The same matched opt1/codegen64/non-LTO8x48+3 SDK cell is terminal-green with exact
  native B8: contiguous176.800ms/135.746 output tok/s and paged182.505ms/131.504,
  commits[129.424,153.479,176.519]ms vs[129.212,155.426,181.469]ms. Paged is now only
  ~3.2% slower in matched wall time versus ~11.6% after device-zeroing and ~31.8% at the
  retained pre-optimization baseline. No new fixture was added.
- [x] The paired gather now also zero-fills the inactive destination tail in its final
  launch when the staging plane fits the existing runtime-word bound, removing the two
  separate staging-zero dispatches without changing the full-capacity contiguous ABI.
  Oversized planes retain the prior bounded device-zero fallback; empty paged prefixes
  explicitly keep that fallback so staging is never left uninitialized. The same matched
  opt1/codegen64/non-LTO8x48+3 public SDK cell is terminal-green with exact native B8 at
  contiguous177.467ms/135.236 output tok/s and paged180.520ms/132.949, commits
  [129.797,153.805,177.178]ms vs[128.897,154.402,179.491]ms. The remaining matched
  wall-time gap is ~1.7%. The first physical attempt was externally SIGKILLed during
  compilation before test entry; residue/kernel checks were clean and one cached retry
  passed. No new fixture was added.
- [x] Re-ran the real mixed-length public-SDK refill shape on unchanged `e72030c`
  source after the paged transport optimizations:4 one-token rows +4 eight-token
  survivors +4 queued eight-token rows,68 generated tokens total, matched
  opt1/codegen64/non-LTO. Terminal-green result: contiguous400.383ms/169.837 output
  tok/s, paged422.572ms/160.919 tok/s, about5.5% paged wall-time overhead. This updates
  the older178.769/136.488 refill snapshot without adding a retained fixture; the
  temporary probe was removed. A clean source-neutral candidate fused device scatter
  append-copy with inactive-tail zeroing to remove fresh-page zero launches. One attempt
  was externally SIGKILLed after test entry; residue/kernel checks were clean and one
  cached retry passed at395.849ms/171.783 contiguous and421.159ms/161.459 paged. The
  paged gain versus accepted source was only ~0.3%, so the extra kernel path failed the
  production-selection bar. Source remains `e72030c`; the actual copy+zero-tail CUDA
  launch is retained dormant in `cuda::performance_candidates` for other-model A/B. Fresh
  vLLM is still unavailable; next prefer that matched baseline, otherwise profile the
  longer-decode paged residual before adding direct page-table attention or overlap.

- [x] Preserve rejected performance implementations as dormant cross-model candidates
  rather than deleting reusable mechanics. The21 Nov sweep reconciled the historical
  "fully removed" entries: selectors/runners/timing harnesses stay removed, while
  reusable kernels now live behind zero-consumer candidate components. The inventory is
  allocation-free lane regrouping; copy+zero-tail;17 BF16 GEMM strategies: the original
  13 LaneBlocked/CTA64/CTA256/M32-K64/paired-unpack/M128/N16 plus row-major shared-input,
  paired-column, split4 and inner-major warp-share, paired-column, unroll8, and the22Nov
  recovery of LaneBlocked shared-row terms64, Rounded-K64 paired BF16 segment-boundary
  conversion, Ordered-K64 weight-only `.cg`, and Rounded-K64 weight-only `.cg`; a padded
  32x32 recurrent U32 transpose in both directions; and cached-GDN launch-bounds
  min8/16/24. Existing already-retained B4/B8 attention, packed private KV, rotary,
  grouped state transport and stateless primitives were intentionally not duplicated.
  The22Nov additions physically compile on SM86; the reconstructed paired-boundary variant
  is byte/status exact against accepted Rounded-K64 on a physical two-segment case.
  Negative A/B results remove selectors/consumers, not these reusable mechanics. Parameter/
  policy experiments (partial residency, pack ordering, page size, CTA width) do not require
  duplicate primitives when the underlying mechanism remains available; invalid ownership/
  ABI designs such as the >32-binding single-launch B8 KV form remain intentionally dead.
  No production selector references these candidates. The initial and final candidate
  CUDA translation units compile through NVRTC on RTX3060/SM86; no model-performance
  claim follows. For old A/B strategies whose literal working-tree source did not survive
  Git/unreachable-blob recovery, the component is explicitly a reconstruction over the
  accepted arithmetic source, not a source-identical historical blob.
- [x] Repair the stale GPU test/feature matrix exposed while retaining candidates:
  unconditional inventory types now have unconditional imports; test-only graph/support/
  quarantine observers follow their actual consumers; `TextPrefillCohort` is handled
  explicitly by legacy cached-GDN manifests; and GDN runtime test helpers use the current
  lane-aware signature. Default, `qualification` and CUDA-native `cargo check --tests`
  pass. The largest `cuda-native-qualification` test and library checks remain
  infrastructure-incomplete because repeated attempts were externally SIGKILLed before
  any Rust diagnostic.

### Next continuation — no live campaign

- [ ] Establish independent large-CUDA distribution/state accuracy (session task44)
  under its declared numerical contract. The earlier three matching IDs/112
  finite domains and CPU-logit NMSE 0.124241/0.090048/0.043837 were diagnostic,
  not a tolerance. Preserve exact small-model references and original failures.
  The existing large composition diagnostic now reuses the independently accepted
  source-call archive reader to measure full-vocabulary and all112 state-domain
  cross-profile error together; CUDA Conv3 is compared explicitly with the retained
  history tail of original Conv4, while recurrent/KV retain their logical mappings.
  Recovered the original HF CPU archive on L5 at
  `$XDG_STATE_HOME/abird/zerogravity/qwen-ordinary-large-rHMls4mk/original-calls-r1`.
  The CPU comparison remains `same_contract_reference=false`. For the first
  real 47-row 27B call on SM86, HF input RMS matched 240,640/240,640 BF16
  words. The native B/A projection matched all 4,512 words against independent
  per-K320 BF16-rounded reductions (Triton dot, FP64 dot rounded at each
  boundary, and Torch with reduced-precision reduction disabled). Default
  upstream `F.linear` differed on 1,188 words for both packed and separate
  projections. This identifies a reduction-policy difference, not a reason to
  change native arithmetic or treat ordinary HF CUDA as the same contract.
  An independent Transformers 5.20.2 / Torch 2.14.0+cu130 eager CUDA forward
  on SM86 now covers the actual 27B source at revision `1d4bf0f2`: prefill47
  and two producer-greedy decodes. Streamed all 851 authenticated BF16 text
  parameters through a single weight window; weights never supplied by the
  candidate. Captured 248,320 logits and all 112 domains per frontier in
  `$XDG_STATE_HOME/abird/zerogravity/qualification/hf-cuda-27b-47plus2.NUa3uXe3/`.
  The manifest SHA-256 is `50b3d7fe760f2164b72f137ac1781e302b7a00d771dc92982a8f112d4fc85543`;
  `raw.bin` contains 387 records (475,708,416 bytes). No new tolerance.
  Native and HF-CUDA independently selected `343,288,830` at frontiers
  47/48/49. Against HF-CUDA energy, full-logit NMSE was
  `0.000160199/0.000135733/0.000136982`; all-state NMSE was
  `0.000583498/0.000576848/0.000549270`. Maximum absolute state difference
  was 7.5 at each frontier. Immutable priors, joined shutdown and GPU retirement
  passed. CPU replay: `bash "${XDG_STATE_HOME:-$HOME/.local/state}/abird/zerogravity/qualification/native-hf-cross-27b-47plus2.niv0SDu8/compare.sh"`.
  Full logits, Conv3, recurrent and
  active KV were compared with explicit layout conversion. At prefill, the
  first layer already differs in 6,373/30,720 Conv3 words. Independently check
  its grouped QKV projection and recurrent update under the declared SM86
  arithmetic before attributing a model bug or claiming exact-contract parity.
  The grouped GDN tile copied canonical Conv3 as `[frame, channel]` instead
  of `[channel, frame]`. Gather and scatter now keep the three frames of
  each channel together; only the existing native-state transport transposes.
  The physical 27B regression passed both one-token history shifts bitwise
  across all 48 convolution layers, immutable priors and IDs `343,288,830`.
  Against HF CPU, NMSE over all 112 state domains fell from
  `0.566129/0.566803/0.566209` to `0.000286/0.000281/0.000272` at frontiers
  47/48/49; full-logit NMSE changed from `0.000083/0.013833/0.027073` to
  `0.000083/0.000067/0.000087`. Prefill logit error was unchanged.
  The test and model shutdown passed; its wrapper’s device-wide idle check
  failed on a separate web server, not a surviving qualification process.
  No performance, independent CUDA parity or new serving claim.
- [x] Extend small CUDA to genuine populated contexts. Qualification-only resident
  trajectories cover both0.8B and2B through exact1K/2K frontiers using the existing64-row
  chunk contract with finite terminal logits/all42 finite state/clean retirement. The
  current **public SDK path now physically passes4K,8K and16K for both models** using one
  retained parameterized qualifier: context-2 prompt tokens +2 generated tokens,
  GPU-rooted per-token observations, exact producer frontiers, exact replay on a distinct
  session and clean shutdown. In the16K slice, the first0.8B attempt was externally
  SIGKILLed during Rust compilation before test entry; residue/GPU/kernel checks were
  clean and one cached retry passed (~62s).2B16K passed directly (~76s), closing current
  public serving through16K. These SDK cells remain serving/continuation evidence only;
  L5 does retain the 0.8B original-HF **CPU** archive at
  `$XDG_STATE_HOME/abird/zerogravity/qwen-context-serving-8SXpaZGt/source-contexts-original-r2-08`.
  The SM86 resident comparison now follows 1,022 original prompt tokens and two
  CUDA-greedy decode calls. At frontiers 1022/1023/1024 all 248,320 logits and
  all 42 state domains were finite. Against the original HF CPU archive, logit
  NMSE was 0.000109/0.000089/0.000108; state NMSE was 0.000145/0.000145/0.000144
  (squared error divided by CUDA energy). Maximum absolute errors were 0.1875
  for logits and 0.3125 for state. These are cross-profile measurements,
  not a tolerance or a same-contract CUDA oracle. The resident
  run, ordinary CUDA HTTP and vLLM 0.33.0 HTTP all selected `580, 324, 264`;
  the two servers returned identical text/usage/finish and retired. The v1
  archive reader uses the producer's original profile spelling, independent
  of the current Rust variant. **32K changed the admission conclusion rather than
  closing execution:** the retained qualifier now accepts32768.0.8B32K entered the test
  twice and was externally SIGKILLed after~20s each with clean residue. A temporary
  assertion that2B32K must refuse exposed a stale assumption: public `QwenCuda` load
  actually succeeds. Current admission has supported streamed-weight fallback since
  `d16f096` (8Nov), whereas the old8.98MiB-over calculation predates that policy.
  The false refusal assertion was removed. Current admission is now directly
  inspectable through a retained host-only API backed by the loader's exact fit helper:
  active1/native0/provider4608MiB gives0.8B32K Resident total=3,427,684,813B and2B32K
  Streamed total=1,925,110,221B (3,762,552,832B source weights streamed, resident=0).
  A direct2B32K qualifier stayed alive~230s before external SIGKILL. Two later current
  compile-only `cargo test --no-run` attempts were also externally SIGKILLed before
  test entry, while the containing dotlink cgroup showed no memory/CPU/pids limit or OOM
  event and GPU stayed idle. Two owner-requested direct trace runs now sharpen the
  boundary: the exact optimized0.8B32K retained public-SDK binary, run with Cargo removed,
  **passes once end-to-end in185.18s** with exact replay/independent sessions/exact
  producer frontiers/clean shutdown, then the next identical run receives explicit
  `SIGKILL from outside` at~80.7s. Record0.8B32K as current capability-passing but
  infrastructure-flaky; do not upgrade this to independent all42 numerical closure.
  Current retained2B32K reruns now close the infrastructure ambiguity: matched optimized
  execution remains alive normally and reproducibly reaches the existing600s
  first-response deadline, failing with the explicit populated-context timeout at
  ~616–617s total rather than SIGKILL. This is a performance/progress result, not
  numerical acceptance. Partial source residency, state-path-first pack placement and a
  bounded16MiB serial source page were tried against the same cell and did not materially
  move the deadline; the production experiments were removed. One real admission debt is
  now removed: ordinary CUDA attention no longer allocates its obsolete capacity-sized
  global scratch reservation because the selected tile-local kernel consumes none. At32K
  this removes138,428,516B, shrinking workspace151,012,757→12,584,241B and making the
  low-level two-root2B model fully resident at4,702,464,913B. Public source-call keeps
  the intentional four logical root slots, but the explicit paged-state policy now prices
  only physically reachable shared-prefix/COW state instead of four full contiguous KV
  slabs. Host admission keeps all2B32K weights resident. Physical public-SDK A/B at the
  same32K capacity/1024-token prompt is283.22s contiguous-streamed versus28.56s
  paged-resident (~9.9x faster), and the full32766-token paged run passes in224.80s
  execution/260.34s wall with exact replay/frontiers and clean shutdown. A generic
  model-start `smart_config` layer now makes this class of choice once at cold start, not in
  the hot path. Modes: Exclusive ignores user values for supported smart knobs; Enabled
  (default) lets per-knob user values override Auto; Disabled uses user values/static
  defaults only. Qwen now has two extensible smart override fields: `state_policy` and
  `native_rows`. Auto evaluates their qualified cross-product with one exact source-call
  preflight per candidate using a fresh ordinal0 VRAM observation, prioritizing resident
  weights > wider native cohort > Contiguous tie. Canonical `QwenCuda` uses Enabled. A
  default2B32K/1024 run logged Auto→Paged and passed in26.51s exact. The existing active8
  public SDK cell now leaves native width unspecified; Auto chose width8 for both the
  Auto→Contiguous and user→Paged4/64 halves, actual cohort publication stayed `{8}`, and
  matched opt1 measured135.979/133.004 tok/s with exact tokens/clean shutdown. Nonzero
  legacy `profile.native_rows` becomes a user override; explicit `Some(0)` forces
  sequential while leaving other knobs smart. Future page geometry, placement,
  kernel/capture policy, etc. should plug into this same generic precedence/report layer.
  Do not repin outputs or resurrect the old refusal rule.
- [ ] Localize ROCm2B C4 warmup and C16/32/64 warmup/timed divergence (task39),
  without repinning expected IDs or attributing an unlocalized failure to kernels.
- [~] Close ordinary27B HIP HTTP504 and populated1K/2K references/serving (task11).
  The historical504 still predates resident75GiB routing, but the20 Nov exact-current
  liveness rerun is now blocked before HIP allocation by the X2 runtime closure, not by
  ZeroGravity serving: both installed clr7.2.4 roots require an LLVM22 library needing
  GLIBC_2.44 while the locked dev shell is glibc2.42. Exact `HIP_PATH/ROCM_PATH` does
  not bridge that ABI mismatch. The temporary reference-free HTTP probe compiled under
  the accepted opt3/codegen16/non-LTO test profile and private child-net isolation was
  accepted, but runtime loading refused before GPU allocation. X2 stayed at the exact
 274,448,384B/0% baseline and was restored to `b599db3`; probe/bundle removed. Repair
  the X2 ROCm environment separately before another27B/ROCm2B run. Update24Nov:
  process-local compatible loader restores actual ROCm SDK execution for all three
  models; see CURRENT_HANDOFF and CURRENT_BASELINE. HTTP/populated context
  qualification and missing approved 66-call/1K/2K references remain separate.
  R10 audit is complete and mixed; R11 remains staged/unlaunched. Review its older
  binary/budget before any fresh successor. Both context captures remain interrupted;
  the waived12GiB host-available threshold is not a current blocker.
- [ ] Continue genuine shared inter-session batching beyond current B8 decode/chunked
  prefill cohorts. Aligned prompt chunks up to the model's admitted chunk size share
  projection GEMMs while retaining private roots; B8 decode reuses the qualified B4
  stateful kernels as two groups. Dynamic grouping remains open, but do **not**
  resurrect the rejected global-active/native-B16 experiment as the next step: a
  same-path0.8B B16 measurement was slightly worse than two B8 groups
  (78.389 vs79.380 tok/s), while2B B16 regressed catastrophically (~44.9s/~42.0s
  warm waves). `MAX_ACTIVE_PER_WORKER=8` and native4|8 therefore remain deliberate
  until a materially different architecture/measurement justifies revisiting them.
  Bounded queueing already handles larger offered populations without widening the
  resident/native ceiling: same non-LTO2B47+3 run stayed exact/native-width8 at
  offered8/16/32 with66.24/68.10/69.06 output tok/s respectively;16 and32 are
  simply two/four queued B8 groups, not hidden B16/B32 execution.
  **21 Nov mixed-prefill grouping candidate rejected.** Current source already admits
  reduction-compatible mixed prompt chunks (for example48/49) into one native B8 and
  shares projection/GDN work, but FlashAttention only batches consecutive equal-row B4
  groups. A temporary source-neutral experiment kept scheduler/fairness/publication
  order unchanged, stably clustered only the private physical lanes by prompt-row count,
  restored logical session/readback order before publication, and let the existing B4
  attention kernel consume every equal-row quartet with per-lane fallback for leftovers.
  It added no GPU allocation or kernel. The exact public-SDK interleaved
  [49,48,49,48,49,48,49,48] +3-output cell remained singleton-exact and native width8,
  but matched opt1/codegen64/non-LTO measured299.985ms on unchanged source versus
  324.231ms and313.585ms with the candidate (~8.1% and~4.5% slower). The Qwen-specific
  wiring/probe was removed, but the allocation-free lane regroup/equal-group primitive is
  retained in `performance_candidates::LaneRegroupPlan` for Qwen2B/27B, Gemma4 and other
  shapes. Dynamic grouping remains open; do not select this candidate for the measured
  .8B cell, but do not treat that loss as a global-model rejection. Move next to the admitted populated-context
  ladder on L5:4K first, then8K/longer-fit cells, reusing the existing64-row contract.
- [ ] Optimize measured CUDA2B/HIP hot paths and run controlled comparisons after
  relevant correctness. Existing short eager/direct-API rates are not general
  HTTP/context/graph performance or proof of vLLM superiority.

### Current real-model feedback — items2/3

- CUDA0.8B/2B: both48-call native schedules now match the unchanged accepted
  references exactly:11919360 vocabulary words/model, all42 state domains/call,
  genuine feedback/frontiers and two repeats. Every case and original invocation/
  group/EOF/device retirement inspected. `native-output-fix-{08,2b}-r1/`;
  frozen binary`ac3b55e3`. Diagnostic milestone, not serving/full-reference or
  matched-performance acceptance. Earlier2B pass and0.8B failure remain.
- Fixed shared output-projection arithmetic: the source uses two interleaved
  K slices below three-quarter64-row tile occupancy, ordered accumulation above.
  Actual47-row output projection matched;48-row projection had43 BF16 differences.
  Typed handle/lifetime/resource/image joins and associated SASS confirm the two
  accumulation chains; no name-only kernel substitution or token-value patches.
  `output-projection-lineage-r{1,2}/`, `output-projection-images-r1/` retain evidence.
  Current recorder's standalone launches still have unsupported-schema argument
  gaps (zero ENTRY bytes); no aggregate-ABI/model-wide lineage grant.
- Extra early-operator capture failed atstep20 when its unchanged GPU snapshot
  arena filled. Its GDN autotuning/state differs from the accepted reference;
  it was not adopted as a replacement. Only fully persisted/hash-checked actual
  projection operands were used diagnostically. `early-operators-08-r1/` and both
  failed/passing native projection scopes retained. First disassembly dependency
  failure and first build-feature error retained; no SDK acquisition.
- Old Nix NVRTC/header paths no longer exist. Fresh native runners use retained
  approved CUDA12.9 package headers/libraries plus installed host C++ runtime.
  Both pre-inference loader failures remain; no SDK download or source repin.
- Original27B latest validation audited: both66-call numerical/state trajectories,
  SDK completion/disconnect and10 lifecycle scopes verified. HTTP504 and original
  BrokenPipe remain. `ordinary-semantic-disposition-r10.json`; not an overall pass.
- Shared source cache now reuses authenticated integrity chunks for adjacent
  page windows within its unchanged budget.30 existing integration tests pass;
  CUDA/HIP release builds pass. No measured serving speedup yet.
- Fresh27B HTTP/SDK scope is staged (`ordinary-semantic-inputs-r11.json`), not
  launched: latest read-only x2 guard12130418688B <12884901888B required.
  Watch`960f23ca` timed out. Owner now waives the12GiB host-available threshold
  and permits swap for new scopes; original guard failures retained. No device change. CUDA regressions
  and the complete assembled gate pass. Signed fixes: CUDA`a57590e`, cache`b9d8355`.
- [x] CUDA C1 quick benchmark: same approved sources/47–50-token inputs,
  greedy3 outputs, BF16/context1024, eager vLLM;8 warmups +16 timed requests/model.
  Mean request latency:0.8B native65.22ms/vLLM90.64ms (1.39× faster);
  2B native114.29ms/vLLM84.34ms (1.36× slower). All outputs and original retirement
  verified in all four runs. No observers or new reference/fixture campaign.
  Load times separately: native6.39/11.96s, vLLM113.13/114.08s; boundaries differ
  (native includes source validation). Short direct-API comparison, not HTTP,
  compiled/CUDA-graph vLLM, long context, batching or general superiority.
  `qwen-cuda-regeneration-tDW0EJ1I/c1-benchmark-summary-r1.json` retains samples.
- [x] CUDA serving hot path now selects directly from packed BF16 logits, returns
  a12-byte greedy packet and reuses the committed device token for decode embedding;
  full-logit readback remains for diagnostics. Same current optimized0.8B feedback
  binary: compact65.944ms vs legacy67.614ms mean, identical IDs/output (~2.5% win).
  Current2B compact feedback111.865ms versus retained native114.29ms/vLLM84.34ms:
  readback helps but is not the principal2B gap. Installed CUDA13.4 NVRTC now emits
  exact-SM cubin under the finite compiler context, avoiding driver PTX-ISA refusal
  without SDK acquisition or driver change. Feedback only; no broader speed claim.
  Next measured optimization target remains2B execution; prior native decode averaged30.97ms/token.
- [x] Shared BF16 GEMV now specializes the common16-lane256/512-term reductions
  at compile time while preserving the exact FMA/segment/lane order. Two quick
  release-feedback samples (LTO disabled only to shorten iteration):0.8B59.494–
  62.306ms vs retained vLLM90.64ms;2B85.383–87.441ms vs retained vLLM84.34ms,
  with identical IDs/output. Existing physical GEMM arithmetic/guard/retirement
  coverage passes. The measured2B C1 gap is now only low-single-digit percent;
  do not add complexity merely to chase ~1–3ms. Controlled standard-release/
  batched comparisons stay separate.
- [x] First ordinary CUDA inter-session decode cohort batches stateless math and
  the vocabulary head across four independent roots while retaining existing
  singleton stateful GDN/KV/attention primitives and atomic publication. Public
  Runtime feedback produced identical `[248068,198,90700]` on every lane:0.8B
  C4 50.50 tok/s vs prior45.04/vLLM60.85;2B C4 41.23 vs prior26.26/vLLM60.55.
  These are quick non-LTO feedback rates, not final matched benchmarks. A B8
  extension was exact on0.8B but flat at50.74 tok/s and was not retained; an
  experimental batched-GDN path diverged after the first token and was removed.
- [x] Narrow cached-GDN convolution batching preserves private recurrent state:
  four decode lanes use distinct retained cache slots for Conv only, then return
  to the existing per-session recurrent path. Rebuilt public Runtime feedback is
  exact `[248068,198,90700]`;0.8B B4 58.08 tok/s,2B warmed B4 ~45.8 tok/s versus
  prior committed50.50/41.23 and vLLM60.85/60.55. Batch code is admitted/prepared
  only when `native_rows=4`; sequential CUDA loads keep the original cold path.
  Quick non-LTO feedback only; broader stateful attention/recurrent batching remains open.
- [x] Cached GDN Decode+Gated now batches the same four cache slots while recurrent
  StateRoot copies stay private. Retained Decode uses gridY batch (`[4,64,1]`),
  Gated uses dense64 head rows; no arithmetic replacement. Public Runtime remains
  exact `[248068,198,90700]`:0.8B B4 63.90 tok/s versus58.08/vLLM60.85;2B B4
  45.50 tok/s, effectively flat versus~45.8 and still below vLLM60.55. Quick
  non-LTO feedback; full-attention/KV remains the next per-session CUDA lane.
- [x] Aligned cached full-attention now shares one B4 physical launch while each
  lane retains its own candidate K/V buffers and publication root. `blockIdx.z`
  selects the private K/V owner; the existing online-softmax arithmetic is unchanged.
  Public Runtime is exact `[248068,198,90700]`:0.8B B4 peaked65.03 tok/s and2B
  46.30 tok/s versus prior63.90/45.50 and eager-vLLM60.85/60.55. The B4 entry is
  precompiled only for `native_rows=4`; sequential loads keep the original path.
  Remaining2B gap is predominantly dense projection/GEMM scaling, not attention launch count.
- [x] Ordinary BF16 projection GEMMs now certify finite BF16 at the existing
  rounded store and OR the same status flag, removing the separate post-GEMM scan.
  Legacy three-buffer GEMM entries remain unchanged for other callers. Public B4
  Runtime remains exact `[248068,198,90700]`:0.8B65.63 tok/s vs65.03 and2B47.17
  vs46.30; eager-vLLM C4 remains60.85/60.55. Quick non-LTO feedback only.
- [x] B4 lane-strided output projection now reuses each BF16 weight load across
  four independent rows while preserving the exact16-lane/512-term per-row FMA
  and lane-add order. Existing physical GEMM qualification passes every synthetic
  case, including N=4/K=1024 at aligned/+4B views with zero mismatches and clean
  retirement. Public Runtime stays exact `[248068,198,90700]`:0.8B67.59 tok/s
  vs65.63/vLLM60.85;2B49.89 vs47.17/vLLM60.55. Quick non-LTO feedback only;
  the remaining2B gap is in broader dense projection execution, not output readback.
- [x] Aligned B4 full-prompt CUDA prefill now shares only row-independent projection
  GEMMs across four private activation/state lanes; embedding, causal GDN/KV/attention,
  candidate roots and publication remain per-session. Admission owns a bounded ~23.5–
  23.8MiB B4 activation arena and sequential loads allocate none. Public Runtime
  returned the same `"<think>"` as sequential on0.8B/2B; quick non-LTO paired warm
  waves:0.8B144.8vs203.2ms and182.3vs330.9ms across two runs,2B186.2vs230.5ms.
  Four distinct equal-length prompts also matched sequential 16-token continuations.
  This initial checkpoint covered equal full prompts<=64; generalized chunking is below.
- [x] B8 extends the same aligned decode/full-prompt path without inventing B8 state
  math: stateless projections and the exact lane-strided output head widen to8 rows,
  while GDN and full-attention run as two qualified B4 subcohorts over distinct roots.
  Quick non-LTO eight-request47+3 feedback is exact `[248068,198,90700]`:0.8B
  76.77 tok/s vs native4 71.90/vLLM-C8 72.20;2B62.59 vs native4 58.22/vLLM-C8
  73.70. Eight equal-length one-token-different prompts matched native4 lane-for-lane
  through16-token continuations. Activation/admission supports only4|8; wider dynamic
  cohort ceilings remain open.
- [x] Chunked/ragged CUDA prefill keeps intermediate native chunks state-only and emits
  compact greedy readout only on each prompt's terminal tail. Scheduler bands are
  compatibility-aware (same frontier/chunk geometry), so unequal tails regroup/fall back
  without padding or root aliasing; shared wave admission uses each model's context rather
  than a hardcoded512-token frontier. Quick non-LTO153-token x8 A/B stayed exact:0.8B
  777.87ms native8 vs961.53ms sequential (~19.1% faster);2B808.91ms vs1204.58ms
  (~32.8% faster). Ragged140/140/155/155/170/170/185/185-token prompts matched
  sequential lane-for-lane. A separate public-serving0.8B641-token x8 check crossed the
  former512 frontier and stayed exact `[561,10993,12681]`/`" The execution fabric"`;
  observed native width8 and warm3072.58ms sequential vs2903.86ms native8 (~5.5%).
  No new numerical tolerance or permanent fixture.
- [x] Partial offered populations now regroup through a shared B2 subcohort instead
  of failing when an admitted B8/B4 wave leaves two aligned rows. B2 shares only
  stateless projection work; stateful GDN/KV/attention stay on the existing private
  singleton path, while B4/B8 retain their qualified stateful cohorts.2B47+3 quick
  feedback stayed exact `[248068,198,90700]`: Count2 45.27 tok/s vs prior singleton
  36.12, Count6 now completes at49.50 tok/s instead of the previous unsupported
  refusal, and Count7 (4+2+1) completes at51.01 tok/s. Router/cohort unit gates,
  CUDA-serving compile and strict Clippy pass. Native model admission remains4|8.
- [x] Ordered large-K prefill GEMMs now use a64-row MMA tile only when rows>64 and
  K>=2048; smaller-K and all rounded/interleaved/lane reductions keep their existing
  kernels. The K/MMA accumulation order is unchanged; only independent physical rows
  share a larger tile. Controlled same-HEAD/non-LTO B4 47+1 prefill A/B on `ccf441d`:
  0.8B138.10->136.25ms and2B147.42->141.21ms, with the same public output. Geometry,
  CUDA-serving compile and strict GPU Clippy pass. This is a shape capability, not a
  Qwen-model selector; keep further row/K tuning measurement-driven.
- [x] Ordered B8 decode GEMMs with K>=2048 now stage64 K terms per tile instead of32,
  preserving the exact MMA sequence while halving K-stage synchronization. C1/B4,
  smaller-K and non-ordered reductions keep the prior kernels. Controlled same-HEAD
  non-LTO2B B8 A/B on `67586eb` stayed lane-exact:47+3 rose68.31->69.11 tok/s;
  decode-heavier47+16 rose147.62->153.61 tok/s (~4.1%). This is a shared shape
  specialization, not a model selector; retain only while longer decode keeps the gain.
- [x] Rounded-segment B8 GEMMs with64-aligned segment boundaries now reuse the same
  K64 staging while preserving the original MMA order and BF16 rounding points.
  C1/B4, interleaved/ordered/lane reductions and non-64-aligned segments keep their
  previous entries. Existing physical GEMM qualification with an added N=8/K=1024
  selected case passes aligned/+4B views with zero mismatches and clean retirement.
  Same-HEAD non-LTO2B B8 feedback stayed exact:47+3 68.83->69.49 tok/s and47+16
  152.93->157.28 tok/s (~2.8% on the decode-heavier run). Shared shape specialization only.
- [x] Interleaved-pair B8 GEMMs now use the same K64 staging for64-aligned K while
  preserving the two original FP32 accumulation chains and32-term chain-switch points.
  Physical GEMM qualification passes the added N=8/K=64 case at aligned/+4B views
  with zero mismatches and clean retirement. Same-HEAD non-LTO2B47+16 stayed exact
  and improved155.36->158.08 tok/s (~1.75%). C1/B2/B4 and other reductions are unchanged.
- [x] Rejected consolidating the four B4 canonical<->native GDN state-copy launches
  into one grouped typed-transport launch in the ordinary CUDA hot path. The candidate
  stayed lane-exact for the accepted2B B8 47+16 continuation, but a same-HEAD non-LTO
  A/B regressed157.47->151.82 output tok/s (~3.6%). The production integration was
  removed rather than retaining slower complexity. Keep the existing checked per-row
  state transport and the already-qualified grouped transport primitives available for
  other model/layout consumers; do not retry this exact launch consolidation without a
  materially different transport/fusion architecture and measurement.
- [x] Retained a model-neutral row-strided BF16 two-segment copy+certificate primitive.
  Caller-owned geometry supplies independent source stride/offset/length for each segment;
  the primitive performs one allocation-free raw-bit copy into two dense row-major outputs
  and certifies exactly the copied BF16 words without owning model/session/root policy.
  Host admission requires even BF16 word boundaries, exact service/extents, bounded rows
  and nonaliasing writable ranges. Physical RTX3060 qualification passes B2/B4/B8 exact
  bytes and destination guards; the B4 case injects BF16 +inf and observes status bit2.
  The ordinary direct-B4 GDN Conv adapter now uses it only for post-kernel row splitting:
  eight per-row BF16 copies plus two certificate launches become one checked launch, while
  the already-qualified/rejected state-transport architecture and GDN arithmetic remain
  unchanged. This saves9 launches per B4 Conv group (18 per B8 GDN layer). Same-HEAD
  non-LTO public canonical47+16 stayed bit-exact. Normal-clock2B paired A/B measured
  156.83->158.15 tok/s (+0.84%); reversed order measured156.01->157.60 (+1.02%). A
  lower-clock pair was also positive151.52->156.06, and0.8B measured204.83->207.54
  (+1.32%). Keep the adapter while these repeatable cross-profile gains hold.
- [x] Retained a model-neutral packed-BF16 private-B4 KV transition primitive, but
  rejected selecting it in the current ordinary CUDA serving path. The primitive owns
  no model/root/publication policy: caller-supplied geometry defines base/chunk/context,
  KV slab and packed-value offset/stride; one launch copies the exact committed prefix,
  appends current BF16 rows, zeros the future candidate tail and reports nonfinite BF16
  through shared status. Guarded RTX3060 qualification passes base/chunk cells
  0+1/64,7+1/64,31+8/64,511+1/1024 and960+64/1024 bit-exactly; the7+1 case injects
  BF16 +inf and observes the expected status bit2 while preserving payload/guards.
  A temporary B4 adapter derived all geometry from authenticated `KvAppend` descriptors
  and composed B8 as two B4 groups, leaving B1/B2 unchanged. Same-HEAD non-LTO public
  2B B8 canonical47+16 stayed exact on all eight lanes, but steady throughput was
  158.00 tok/s baseline versus157.90 candidate (~0.07% slower). Production integration
  was removed; keep the qualified shared primitive for other model/layout consumers
  where fewer transition boundaries may provide a measured win.
- [x] Retained source-exact batched rotary core primitives for future heterogeneous
  inter-session grouping, but rejected selecting them in the current ordinary CUDA B8
  decode path. The shared kernels accept independent per-row positions (plus an
  equal-position specialization) and preserve the existing FP32-FMA/BF16-boundary
  arithmetic without owning model/root/scheduler policy. Physical RTX3060 qualification
  compares B4 positions `[0,7,511,1023]` and repeated `[37,37,37,37]` against four
  independent source-exact rows bit-for-bit; rotary core launches reduce12->3. A
  temporary full BF16 adapter also qualified exact at8 launches versus32 per-row
  launches. The first serving adapter used host position writes and badly regressed;
  the equal-position specialization removed that regression, but controlled public2B
  B8 canonical47+16 pairs were not robustly positive: one normal-clock pair measured
  156.999->158.878 tok/s (~+1.2%) while a lower-clock pair measured126.135->124.736
  (~-1.1%), with all continuations exact. Production allocation/selection was removed.
  Keep the qualified batch math for future ragged decode or another model/backend, and
  only re-enable a hot-path adapter with a clearly repeatable measured win. A follow-up
  shared `angles_batched_explicit` primitive now carries up to eight independent positions
  directly in the launch packet, avoiding both a device position buffer and an H2D position
  write while still owning no model/session/root policy. Physical RTX3060 qualification is
  bit-exact against both the existing position-buffer batch form and independent source-exact
  rows for B2 `[0,1023]`/repeated11, B4 `[0,7,511,1023]`/repeated37, and B8
  `[0,1,7,37,511,512,1023,2047]`/repeated73; the rotary core remains3 launches versus6/12/24
  per-row oracle launches. A temporary cohort-owned BF16 adapter for the new primitive was
  again rejected and fully removed: the current `0f0af04` 2B ragged baseline completed
  exactly at160.678 output tok/s, while enabling the adapter repeatedly exceeded the same
  execution window during model load (at both2B and0.8B) and therefore produced no controlled
  positive serving evidence; an earlier exploratory candidate was only151.559 tok/s and noisy.
  Retain the allocation-free scalar-position primitive, not the unproven production adapter.
- [x] Retained a model-neutral ragged private-B4 cached-attention primitive. The aligned
  constructor remains a convenience wrapper, while the physical kernel can bind four
  independent causal frontiers and four independent private K/V owners without owning
  session/root admission policy. Physical RTX3060 qualification at bases
  `[0,17,63,127]` matched four accepted B1 launches bit-for-bit with zero BF16 mismatches
  and zero status flags. Keep this primitive available for dynamic/ragged model schedulers;
  higher layers must still authenticate each base against its own committed private root.
- [x] Enabled genuine ragged native cached-decode cohorts through the shared ordinary-source
  execution path without weakening prefill alignment. CUDA source wave policy now permits
  unequal decode frontiers only; source-call admission authenticates each invocation base
  against that session's committed private root before reader/workspace admission. Ordinary
  CUDA carries explicit per-lane positions for rotary and private stateful fallback, passes
  per-lane bases to the retained ragged B4 attention primitive, and no longer abuses a
  contiguous-token `Step` to represent four independent GDN sessions. Public RTX3060 source
  acceptance compared every generated token against serial B1 on distinct prompt frontiers:
  0.8B B8 counts `[47..54]` published width8 with producer frontiers `[48..55]`; 2B B8
  reproduced the same exact result; 0.8B B4 counts `[47..50]` published frontiers `[48..51]`;
  and the B2 fallback counts `[47,48]` published `[48,49]`. All eight-token continuations
  matched B1 exactly and each run observed native publication sequence1 plus seven native
  publications total. This is correctness/admission qualification, not a standalone perf claim.
- [x] Rejected collapsing the two B4 cached full-attention launches in B8 decode into a
  new additive B8 attention kernel. The candidate preserved the accepted2B 47+16 output
  exactly, but controlled non-LTO feedback was only156.21->157.37 output tok/s (~0.74%)
  and overlapped normal clean-run variation (~157.5 observed separately). The extra
  kernel ABI/code was removed. Keep the accepted singleton/B4 attention primitives;
  revisit wider attention only with profiling evidence or a materially different fused
  design that removes more than one launch boundary.
- [x] Rejected widening the accepted ordered B8 K64 GEMM from a64-column/4-warp tile
  to a128-column/8-warp tile. The generic candidate passed physical RTX3060
  M=256/N=8/K=2048 qualification at aligned and+4-byte views with zero mismatches,
  intact guards and clean retirement, and preserved the accepted2B47+16 token sequence.
  Controlled same-HEAD non-LTO serving regressed158.25->154.81 output tok/s (~2.17%).
  The specialization and temporary qualifier/runner were removed. Keep the accepted M64
  K64 primitive; do not trade occupancy/scheduling headroom for a wider M tile without
  new profiling evidence.
- [x] Rejected widening the generic ordered K64 row tile from N8 to N16 for large-K
  projections. The candidate reused the exact ordered MMA sequence and only doubled
  independent row fragments/staging; physical RTX3060 M=256/N=16/K=2048 qualification
  passed aligned and +4-byte views with zero mismatches, intact guards and clean
  retirement. Direct synchronized M=8192/N=16/K=2048 timing was materially worse than
  two accepted N8 launches: 362.4us mean/363.1us median versus 300.1/296.9us (~20.7%
  slower by mean). The specialization and temporary qualification/timing harness were
  removed. Keep N8 as the reusable small-row ordered K64 primitive; a future N16 path
  should use a materially different kernel/occupancy strategy rather than wider staging.
- [x] Rejected cooperatively caching/widening the B8 lane-strided input slice in shared
  memory. The candidate preserved the accepted 16-lane/512-term FMA and lane-reduction
  order and kept the original direct-input B8 kernel as a separate primitive; only input
  transport changed. On the representative M=8192/N=8/K=2048 head-page geometry,
  synchronized RTX3060 timing regressed613.1us mean/665.7us median ->873.5/875.9us
  (~42.5% slower by mean). Shared staging/synchronization cost dominates the repeated
  cached BF16 input loads/widens here. The candidate and timing-only harness were removed;
  retain the accepted direct-input B8 lane-strided primitive.
- [x] Rejected a register-only paired-column B8 lane-strided mapping. Each 16-lane
  subgroup computed two independent output columns and reused each loaded BF16 input
  value across those columns without shared memory or synchronization; the exact
  16-lane/512-term segment, FMA and lane-add order was unchanged. Physical RTX3060
  M=8192/N=8/K=2048 A/B was bit-exact with zero status flags, but regressed on both
  alternating synchronized passes: 0.5825ms -> 0.6598ms mean (~13.3% slower), then
  0.5319ms -> 0.6917ms (~30.0% slower). The doubled independent accumulator pressure
  outweighs the saved input loads. Candidate kernel/qualification code was removed;
  keep the accepted one-column-per-subgroup B8 primitive.
- [x] Rejected replacing the accepted B8 lane-strided eight-row accumulator with two
  four-row CTA groups inside one launch. The shared candidate preserved the exact
  16-lane/512-term reduction and passed physical N=8/K=1024 aligned/+4-byte qualification
  with zero mismatches and clean retirement. Direct synchronized M=8192/N=8/K=2048
  timing was slower: candidate681.9us mean/679.8us median on the first pass and
  716.5/696.2us on the second, versus the accepted B8 kernel604.4/663.6us. The candidate,
  timing-only harness and temporary serving runner were removed; retain the current B8
  weight-sharing primitive and do not split its row accumulators without new evidence.
- [x] Added reusable model-neutral BF16 layout transport and explicit GEMM input-layout
  primitives, then selected them only for the matching ordinary-CUDA B8 decode head.
  `DenseRows`/`launch_row_major_to_inner_major` bit-preserve `[rows,inner] -> [inner,rows]`
  into caller-owned scratch with bounded geometry, non-aliasing and nonfinite status;
  `Bf16GemmInputLayout::{RowMajor,InnerMajor}` keeps layout independent of reduction math.
  The inner-major kernel is currently admitted only for the already-qualified B8
  `LaneStrided{lanes:16,terms:512}` reduction: one aligned16-byte load supplies the eight
  independent BF16 row values at each inner position while preserving every per-row FMA,
  512-term segment and final lane-add order. Physical RTX3060 qualification proves the
  packer exact (including nonfinite certification), proves inner-major output/status
  byte-identical to row-major, and the full existing GEMM matrix remains zero-mismatch with
  guards/retirement intact. Alternating synchronized M=8192/N=8/K=2048 timing measured
  row-major0.4476/0.4534ms versus inner-major0.1351/0.1352ms; the pack is0.0377ms. A
  31-page head proxy including one pack measured13.696->4.557ms (~3.0x faster). Controlled
  same-tree non-LTO public2B B8 canonical47+16 serving preserved exact IDs/text and improved
  853.507ms/149.969 tok/s ->728.439ms/175.718 tok/s (~14.7% lower latency, ~17.2% higher
  throughput). A noisier hot-clock repeat remained non-regressing but narrowed to
  824.670ms/155.214 versus811.779ms/157.678. Production selection is geometry-only, reuses
  the existing cohort activation arena (no request allocation), and leaves B2/B4/prefill
  on the existing row-major path so the primitives remain available to other models/graphs.
- [x] Extended that same model-neutral inner-major lane-strided GEMM contract to B4
  without changing its `LaneStrided { lanes:16, terms:512 }` arithmetic. The new B4
  entry reads four independent BF16 rows from one aligned8-byte `uint2` load per inner
  position, while preserving the existing four FP32 accumulation chains, 512-term
  segmentation, lane-add order and BF16 output/status semantics. The shared selector
  admits `InnerMajor` by reduction geometry at B4/B8 rather than model identity, and
  the existing generic row-major->inner-major transport supplies the packed input.
  Physical RTX3060 qualification now checks B4 and B8 against their row-major kernels
  bit-for-bit with zero status. Direct M=8192/K=2048 B4 timing including the pack was
  0.272618ms row-major versus0.124513ms pack+inner-major. The ordinary CUDA B4 decode
  head therefore selects the same shared layout path using its existing cohort scratch;
  B1/B2 and prefill remain unchanged. Same-tree non-LTO public2B B4 ragged47..50 +16
  output A/B preserved identical IDs/text on all lanes and measured103.434->113.370
  output tok/s (618.755->564.521ms); after restoring the candidate following baseline,
  a fresh reverse-side run measured115.015tok/s/556.447ms. Keep both the primitive and
  adapter while this repeatable gain holds; neither owns Qwen/session/root policy.
- [x] Extended the same inner-major `LaneStrided { lanes:16, terms:512 }` family to B2.
  The shared B2 kernel reads the two independent BF16 rows as one aligned4-byte word per
  inner position, shares each weight load, and preserves two independent FP32 chains,
  512-term segmentation, lane-add order and BF16/status behavior. Geometry selection now
  admits InnerMajor at B2/B4/B8 with natural4/8/16-byte alignment respectively; no model
  identity or scheduler policy enters the GEMM primitive. The permanent RTX3060 qualifier
  passes B2/B4/B8 bit-for-bit against row-major with zero status. The ordinary CUDA decode
  head selects the packer for genuine width2 leftovers as well, while B1 and prefill remain
  unchanged. Same-tree non-LTO public2B two-request47/48 +16-output A/B preserved identical
  IDs/text and measured60.264->66.784 output tok/s (530.998->479.158ms); after restoring
  candidate following baseline, the reverse-side run reached68.943tok/s/464.151ms. Retain
  the B2 primitive and adapter while this repeated ~10%+ gain holds.
- [x] Added a reusable ordinary-CUDA `SigmoidMultiply` primitive without coupling it to
  Qwen scheduling. It performs the existing sigmoid, writes the same BF16-rounded gate
  as an explicit output, widens that exact rounded value, then performs the existing
  multiply and writes the final BF16 output in one launch. Its public source-neutral
  primitive/plan contract retains both SSA outputs and only the already-valid exact
  Input<->Output alias. RTX3060 physical qualification against the original two-launch
  sequence passes rows1/2/8/17/64 with bit-exact gate bytes, bit-exact final bytes and
  identical status; row17 deliberately injects +inf and both paths report status2.
- [x] Rejected selecting that fused primitive for the current2B B8 cached-decode
  sigmoid->multiply pair. Exact canonical47+16 output IDs were preserved, but paired
  non-LTO public-runtime measurements reversed with execution order: baseline158.943 vs
  fused156.946 tok/s (-1.26%), then fused159.035 vs baseline157.030 (+1.28%). Averaging
  both orders is effectively identical (baseline157.9865, fused157.9905 tok/s). The
  cohort peephole/adapter and temporary runner were removed; keep the independently
  qualified primitive for other models/graphs. Singleton selection was never enabled,
  because it would collapse the existing cancellation cut between the two logical nodes.
- [x] Retained model-neutral ragged prefill cohort execution without broadening compiler
  or numerical authority. `CohortRowSpans` owns only checked packed-lane geometry;
  ordinary-text `RowExtent` separates mathematical active rows from a stable plan-bounded
  pointer ABI; `PrefillProjectionClasses` derives compatibility from the complete
  authenticated static plan's exact all-row GEMM reduction signature; and
  `RuntimeWordTransport` provides one source/ABI for runtime-strided checked word copy/zero.
  No primitive contains model-family row thresholds, session/root policy or scheduler
  authority. Qwen's adapter only requires the same committed base and asks the source model
  whether row counts are structurally compatible. Each lane advances its own private root
  by its actual prompt rows; state-only/terminal grouping remains the generic scheduler's
  `prefill_has_successor` contract. Bounded activation/GDN views use the already-admitted
  max-row workspace and runtime active-row scalars, so mathematical rows are never padded.
  Host regression coverage proves active47 and active64 reuse one physical ordinary-text
  pointer ABI and that all GDN prefill stages reuse one bounded compiled ABI. A direct
  RTX3060 physical qualifier proved runtime-strided copy/zero exact with untouched gaps and
  outer guards. Public0.8B physical parity covered terminal ragged rows48..55 and the harder
  nonzero-frontier case112..119: all eight sessions first committed the same64-token
  state-only prefix, then ragged48..55 tails at frontier64; B8 outputs matched independent
  B4/sequential references exactly (`[264,264,264]` each lane) with clean shutdown. Fair
  same-tree non-LTO2B public serving on prompts47..50/16 outputs improved B4
  48.688->108.883 tok/s (~2.24x), and prompts47..54 improved B8
  48.290->178.399 tok/s (~3.69x), with identical IDs/text. An eight-shape same-process
  singleton reference stress can exhaust the existing cumulative PTX budget; native B8
  itself does not. References were split rather than weakening that compiler bound.
- [x] Ragged prefill terminal-head collection now reuses a model-neutral indexed BF16
  row-gather primitive instead of launching one last-row copy per lane. The primitive owns
  only exact source/output geometry, caller-supplied row indices, BF16 nonfinite
  certification and inner-major storage; it has no Qwen/session/root/scheduler policy and
  independently accepts every even width 2..8. The ordinary cohort derives each selected
  row from `CohortRowSpans`, gathers all terminal hidden rows in one launch, and feeds the
  already-qualified B2/B4/B8 inner-major head GEMM directly. RTX3060 physical qualification
  passes widths2/4/6/8 with exact BF16 output bits and expected status. Public0.8B
  prompts47..54/16-output B8 matched the eight independent singleton references exactly
  (all lanes emitted sixteen token IDs 264). Controlled same-HEAD non-LTO serving improved
  0.8B 199.451->210.127 tok/s (~5.35%) and2B 168.949->177.566 tok/s (~5.10%), with
  identical IDs. A reconstructed post-baseline0.8B run reconfirmed208.038 tok/s and exact
  outputs before the temporary benchmark harness was removed.
- [x] Ordinary CUDA rotary now consumes the already-retained source-exact B2/B4/B8
  batched rotary primitives instead of replaying the scalar eight-launch sequence for
  every token row. The wrapper greedily decomposes each contiguous causal span into
  8/4/2/1 physical groups; `Step`, session/root admission and the <=64-token causal-call
  contract are unchanged, and the underlying `angles_batched_explicit` primitive remains
  independently useful for heterogeneous positions in other models/graphs. Scratch grows
  only to one reusable B8 working set and is reused sequentially across groups. The direct
  RTX3060 wrapper qualifier exercised a47-row 8+8+8+8+8+4+2+1 span and matched the old
  scalar path bit-for-bit for query, key and status while reducing rotary launches
  376->64. The retained core qualifier also passes heterogeneous/repeated B2/B4/B8
  positions exactly. Same-HEAD non-LTO public serving on ragged prompts47..54 with16
  outputs preserved every ID (sixteen `264`s on all eight lanes):0.8B measured
  202.112->239.989 tok/s (+18.7%) in the first A/B and197.228->215.264 (+9.1%) after
  reversing build order;2B measured175.777->191.677 tok/s (+9.0%). Retain the shared
  wrapper integration; no Qwen-specific mathematical primitive or scheduler policy was
  added.
- [x] Evaluated selecting the retained heterogeneous-position B2/B4/B8 rotary primitive
  for ordinary unequal-frontier decode cohorts. The source primitive itself remains
  retained/qualified (`265e970`) for other models/graphs, but the ordinary decode
  consumer was rejected: public0.8B prompts47..54/16-output B8 preserved identical IDs,
  yet same-HEAD non-LTO A/B was order-sensitive and effectively neutral
  (224.499->226.805 tok/s first order, then225.880->225.249 after reversing build order;
  ~+0.37% averaged). The temporary `enqueue_positions` wrapper selection and benchmark
  harness were removed rather than adding maintenance surface without a stable gain.
- [x] Small CUDA populated-context qualification now covers0.8B/2B at1K and2K.
  Each cell starts from the accepted47-token prefill, advances by genuine64-token
  state-only chunks to the exact context frontier, emits finite terminal vocabulary
  logits, reads all42 finite state domains, and shuts down cleanly. Initial greedy
  token remained248068 and terminal greedy token248046 in all four cells. The0.8B
  legacy directory used its already-retained source receipt;2B used the compiled
  inventory-authenticated source directory. Temporary feedback runner was not retained.
- [x] CUDA offered C1/4/8/16/32/64 sweep:0.8B native45.59/45.04/45.46/45.55/44.80/refused,
  vLLM36.94/60.85/72.20/87.79/91.22/95.56 output tok/s;2B native26.24/26.26/26.32/
  refused/refused/refused, vLLM34.88/60.55/73.70/87.17/90.55/88.01. All measured
  outputs and original retirement verified. Native singleton, independent live
  sessions; vLLM eager active8, higher offered populations queue.47–50 input/3output
  tokens, context1024; exploratory direct-API timing. Native throughput does not
  scale; capacity refusals preserve private prior/candidate roots and budgets.
  `qwen-cuda-regeneration-tDW0EJ1I/population-benchmark-summary-r1.json`.
- [x] x2 ROCm runtime acquired under owner approval; fixed12GiB available-host
  threshold waived, swap≤8GiB permitted in fresh scopes. Identity/ownership,
  native budgets/deadlines, driver and host privileges unchanged. Official RDNA
  image digest`19ad8dc5fb3012f2d5810995f73e8bf069302056d2b4aa6fdf2d2ae5fa9a68ab`
  supports gfx1151. Actual packages: Torch2.11.0+rocm7.14.1,
  vLLM0.23.1.dev1+g9ddef7117.d20260901.rocm714, Transformers5.16.1.
  Device-free LLM import failed (GPU-dependent platform detection); retained.
  Metadata probe and all three GPU model executions subsequently ran.
- [x] Native HIP SDK timing scope:0.8B/2B C1..64 and27B C1. All39 waves,
  expected IDs, distinct session roots and original per-model/unit retirement
  verified. Native27B timed requests243.61/239.08s; higher populations not run,
  not memory refusals. No native fused batching.
- [x] ROCm vLLM0.8B/27B offered C1..64: all outputs and original retirement
  verified.2B C1/C8 whole cells match; C4/16/32/64 remain failed comparisons.
- [ ] Resolve ROCm2B batch-dependent output mismatch. Retained
  `qwen-rocm-benchmark-3gteresx/vllm-2b-summary-r1.json` confirms C4 warmup
  wave0/request_index3 differs, despite0/8 timed mismatches. C16/C32/C64 have
  2/32,2/64,6/128 timed mismatches, plus1/1/3 warmup mismatches. Expected
  [95726,26516,220], actual[95726,98019,271]. Warmup failures count; earlier
  “C1/C4/C8 match” shorthand was incorrect. Original summaries/logs unchanged.
  Failed run/source bytes/shutdown/original retirement retained. Cause unlocalized;
  not established as a ROCm kernel bug. Do not repin expected IDs or count these
  cells as accepted matched speedups.

Historical24GiB-total native sweep; output tok/s including prefill, offered clients.
Resident27B75GiB results are separate under signed`d16f096` below:

| C | HIP0.8B | vLLM0.8B | HIP2B | vLLM2B | HIP27B | vLLM27B |
|---|---:|---:|---:|---:|---:|---:|
|1|12.51|57.81|6.85|34.14|0.01243|3.85|
|4|12.28|79.12|6.96|60.23†|not run|7.18|
|8|12.14|125.70|6.86|74.85|not run|9.25|
|16|12.02|140.86|6.83|86.51†|not run|10.74|
|32|12.07|150.25|6.77|92.56†|not run|11.72|
|64|12.01|154.04|6.77|95.35†|not run|12.07|

- † Warmup or timed output mismatch; whole cell is not an accepted matched comparison.
- Same canonical47 input/3 greedy outputs/model, context1024, one warmup and two
  timed waves/cell. Both active limits8; above8 queues. Native physical batch1;
  vLLM actual peak-active/batch width uninstrumented.
- Native raw-text SDK delivery vs vLLM token-ID direct API; native CPU-source
  arithmetic vs stock ROCm BF16 execution. Not bitwise equivalence/full qualification.
- Native27B default24GiB TOTAL (including4GiB context) streams weights; vLLM uses78%
  of96GiB and loads50.22GiB weights. Not resource-matched. Native small scopes
  overlap runtime acquisition; device-free probes overlap part of27B. Exploratory.
- Load timers native/vLLM seconds:0.8B19.54/183.41,2B26.78/187.11,
  27B111.79/209.05. Different boundaries, not matched process cold starts.
- Native summary: `qwen-cuda-regeneration-tDW0EJ1I/hip-native-benchmark-summary-r1.json`.
  Runtime/results/audits: XDG state `qwen-rocm-benchmark-3gteresx`,
  `vllm-{08,2b,27b}-summary-r1.json`. All GPU owners retired; no active campaign.
  Benchmark helpers release-built/executed; subsequent assembled CPU gates passed
  (`composition-final-gate-r2.log`, `budget-final-gate-r1.log`).
  Reader preallocation repair passed and landed in`4f1e827` with its assembled
  final gate and ownership/dependency review.

### Ordinary27B — retained qualification chronology

Source/geometry/storage/streaming and numerical/SDK/lifecycle work below landed
by`4f1e827`; resident-budget qualification is signed`d16f096`. Preserve historical
failures and scope limits, but use the current continuation queue above rather
than old “remaining” milestones to select work. HTTP/context closure is still open.

- [ ] Complete actual27B ordinary HIP/SDK/serve, not the finite two-position route.
  Authenticated `Qwen/Qwen3.8-27B` geometry now drives the same ordinary template:
  64layers,112domains, untied head,851text roles/18shards. Finite CUDA profiles
  remain closed; source geometry grants no execution or numerical acceptance.
- [ ] Qualify bounded weight streaming and source/physical final readers.
  Whole-source BF16 storage is priced before upload; use existing source-page
  transport when resident weights plus workspace/roots/native owners exceed the
  default24GiB total including4GiB context. Explicit residency uses the separately
  admitted75GiB total; host ledger remains16GiB. Original
  source extent is separate from resident allocation; no float kernels changed.
- [ ] Independently audit the original CPU capture before native comparison.
  Existing approved source/image,66 genuine calls/two repeats, full64layers,
  fresh47/48/49/50 and uniform/ragged512→514. Capture completed:66 calls,
  19848 records,22126120608 raw bytes; contemporaneous foreground/group/container/
  EOF retirement recorded before owner receipt. Independent audit now passes
  all6 cases/6533182464 float words/851 roles, full digests, natural feedback and
  repeats. Accepted manifest`f226ad21`; raw`d9690f46`. No HIP parity, serving or
  CUDA-oracle claim follows. Accepted archive staged on x2 with full stream hashes.
  NativeR4 observed child exited0:66calls/6533182464 exact words, full vocabulary,
  natural feedback, independent roots and source/native final readers independently
  audited in `native-observed-reviewed-r4.json`. The supervisor then failed its
  stale descriptor-proxy PID/executable guard, before x2 rebooted. Observer-free
  never started; original terminal/results are absent. Preserve this failed
  campaign and limited observed acceptance; no full-R4/serving acceptance.
  Observer-free-only continuation keeps frozenR3/references; no observed rerun.
  Fresh guard pins boot/PID/starttime/executable without changing device/KFD/busy
  or12GiB checks. R6 staged but superseded unexecuted after
  review: mainPID0 did not ensure descendant retirement; post-start errors could
  skip watcher attachment. Watch`566a9940` cancelled. R7 reviewed/fixed/staged;
  pure/output controls and four stubbed-OS failure injections pass: launch
  timeout, receipt failure, transient status and interrupted wait. Observation
  survives these errors; signals stop only the exact owned invocation; attempted/
  indeterminate scopes are not labelled unrun. R7 manifest`730bcdeb`; watch
  `e89ad3c8` succeeded. Fresh guards/pins/unit/path checks passed with13650759680B
  available. Observer-free R7 launched2026-11-05T12:41:41Z, invocation
  `a31ca21457a24796ad21fb1ad0e3798e`. Only `state-parity`, unchangedR3/reference.
  Original terminal2026-11-05T14:37:14Z proves nonce/invocation, absent owned
  cgroup/KFD[]/busy0 and no supervision errors. Independent
  `native-state-reviewed-r7.json` passes all66calls/3137737728 state-logit words,
  611450880 KV-tail words, independent roots/natural feedback/final owners.
  Job2666 completed; monitor2667 stopped after retrieval/audit. R4 supervisor
  failure and missing original terminal remain; no full-R4 acceptance. Do not
  rerun observed numerics, duplicate launch/restage R7 or revive R6.
- [ ] Run actual-source admission, full-vocabulary/state parity, observer-free
  execution, cancellation/replay/final-reader and ordinary serving checks; then
  the complete assembled gate. Host tests/strict feature checks pass15 tests,
  including retained finite-source boundaries and exact managed manifest.
  Two earlier host failures (stale helper argument/new frontier assertion) are
  retained and corrected; call-free frontier stays0, runtime calls own extents.
  Evidence: XDG state `qwen-ordinary-large-rHMls4mk`; implementation integrated
  by`4f1e827`, with HTTP/context exceptions preserved above.
- [ ] Finish additive BF16/F32 GDN source storage qualification. Canonical host
  and x2 hostR2 exposed the same exact-type refusal: all48 original large-source
  `A_log` and GDN norm tensors are BF16; small-source F32 remains required.
  Shared CPU-source GDN descriptors now accept both independently, retaining
  original dtype/bytes and exact widening through existing upload; CUDA's F32
  contract stays closed. Model-source validation still requires its pinned types.
  Shared descriptor/ordinary-plan/storage regressions and strict checks pass;
  R7 release diagnostics/SDK built, but actual-source final-reader test failed
  on the tokenizer's old single-source pin. R6's test-helper type error remains.
  Tokenizer JSON differs only by seven added-token entries (33 total; max21B):
  source-specific BPE/automata accounting now shares the same authenticated
  NFC/Split/ByteLevel machinery and global owner; original26-token pricing stays.
  R9 assembled validation passes:22 tokenizer plus8 owner-accounting tests per
  exact source, strict HIP/CUDA consumers, release diagnostics/SDK and actual27B
  canonical source/plan/tokenizer/final-reader test. Small-source pricing stays
  unchanged; R8's incorrect special-token test expectation remains as a failure.
  Canonical514/active2 plan streams53786705920B original weights; host14720655712B,
  physical device15439853568B including4GiB context; estimates, not reservations.
  Repaired binariesR2 frozen unqualified. x2 host-capacityR3 passes all28 cells:
  contexts512/1K/2K active1/2/4/8 admitted as estimates;4K–32K refused under the
  original host/device caps. Source recheck and exact-invocation idle retirement
  pass. Frozen binariesR1 remain unqualified and predate both repairs.
  x2 hostR1 failed before source IO on noclobber lock opening; R2 source refusal
  retired its exact invocation/cgroup with KFD empty; both were host-only.
  Independent1K/2K original capture was interrupted by SIGTERM, child137; owned
  foreground/group/container/EOF retirement is recorded. Partial archive remains
  unqualified:104calls/3888records/all104 digests were the target, not a result.
  Host-private successorR2 preserved byte-identical inputs and R1's missing
  original-name absence evidence; it also received SIGTERM/child137, after11/104
  logged calls. Cleanup recorded; both partial archives remain unqualified.
  No active capture or accepted populated-context reference. A successor requires
  fresh identity and reviewed supervision. Shared scopes preserve small-model
  1K–16K and add large1K/2K schedules. R10 passes19 host reader controls/strict
  checks and release assembly; frozenR3 production bytes equal accepted hostR2.
  Capacity/refusal and reader preparation do not qualify actual contexts.
  Sequential C1 HTTP JSON/SSE/disconnect/replay coverage is authored separately
  from concurrency; existing population scopes stay unchanged. R11 stopped on
  a test-only constant-assert lint; runtime guard corrected. R12 strict/release
  assembly passes (1 host test,8 physical scopes ignored); SDK-onlyR4 frozen.
  Only HTTP qualification support differs from frozenR3; production and native
  example bytes are unchanged. No new HTTP physical acceptance.
  R5 lifecycle/SDK/sequential-HTTP campaign and terminal retrieval/audit are
  prepared only:13 fresh scopes. Its original full-R4 gate cannot pass after
  interruption. Successor R8 consumes limited observedR4 + accepted observer-freeR7
  honestly; same nativeR3/SDK-onlyR4 and deadlines/limits. Exact-owned supervisor
  failure controls and attempted/indeterminate/unrun runner controls pass;
  manifest`e8a35f90`, never staged/launched. Review found inter-case descendant,
  signal-handler lock and unit-name signal races. R8 preserved; R9 preparation
  adds case-cgroup checks, lock-free flags and pidfd-bound cancellation. Eleven
  ownership/four supervision controls pass; independent review found no launch
  blocker. Fresh exact guard/pins/paths passed; R9 exclusively staged and launched
  once2026-11-05T16:20:39Z, invocation`26c8c471c5f44b63896052bae63d596e`,
  nonce`9753bbec952d432abcf9562a33ddf8c8`; manifest`05e6cd11`, supervisor2729,
  monitor2730. SDK-complete/disconnect and healthy/session-known/snapshot-known/
  pending-known/readback-known/snapshot-readback-known exited0 with pass markers.
  HTTP-sequential failed101/HTTP504 at `qwen_hip_http.rs:98`, unchanged180s deadline;
  303.74s is cell duration. Stable live snapshot binds exact invocation and the
  HTTP after-boundary runner-only cgroup/KFD[]/busy0. All13 scopes then completed;
  independent retrieval/audit verifies12 semantic scopes plus HTTP101/504,
  authentic original retirement and no supervision errors.52 ordered case events/
  26 runner-only boundaries checked; indeterminate/unrun empty. Disposition:
  `ordinary-semantic-disposition-r9.json`. Original auditor's clean-supervision
  predicate also required semantic process success; supplemental disposition
  separates successful retirement from HTTP failure without changing old bytes.
  Staging log's inherited uppercase R8 labels are stale; filenames/hashes are R9.
  Never manufacture R4 terminal evidence. Retained-service bytes include state/
  scratch; do not confuse them with weight residency.
  Main now implements shared strided projection output/grouped partial windows
  for the concrete HTTP failure. Float operations/reductions/BF16, page/full-K,
  owners/cancellation and budgets are unchanged; all direct/prepared callers
  updated. Eight host mapping/status/scratch/extent controls and strict HIP/CUDA/
  Vulkan consumers and corrected R14 release assembly pass. Preserve R13's
  test-only integer-inference failure. FrozenR5 executed in R10: all15 scopes
  attempted,14 exited0 and HTTP101/504 retained. Logs report66 observed plus66
  observer-free calls, zero mismatches; independent retrieval/audit remains open.
  Original terminal records retirement for invocation`6448edba84244c1b9eb339908a7a2618`,
  nonce`42cfc1bc2aa8407ba8b1ceb07143254c`, owned cgroup absent/KFD[]/busy0;
  output errors include `BrokenPipeError(32, 'Broken pipe')`. No clean-supervision,
  whole-campaign or numerical acceptance before independent disposition.
  R10 is finished, not live; never restage/relaunch or overwrite its artifacts.
  Grouping did not resolve HTTP504; localize measured latency without changing
  deadlines or budgets. Row grouping is not cross-session native batching.
  No measured speedup, populated-context acceptance, current full gate or signature.
  Owner requires shared, additive capabilities—not per-model forks.
- [ ] Complete independent CUDA references on l5; Main owns implementation and
  execution, no new or resumed subagents. Authenticate runtime/provider/source/kernel identities; fresh
  captures do not replace missing legacy executable authority.
  XDG run `qwen-cuda-regeneration-tDW0EJ1I`: exact RTX3060 UUID/SM86, driver595.91.07;
  original retained image passed a CUDA tensor probe. Runtime-addressable memory
  is6088359936B, distinct from physical6GiB; initial equality assertion failed and
  is retained. Upstream vLLM image then failed LLM import on CUDA13 torchcodec.
  Existing CPU-codec image`f57d77f5` (no installation/download) runs both0.8B/2B:
  two actual47-token greedy requests/model produce `[264,264,264]`; source hashes/
  identities before/after and original foreground/group/container/EOF inspected.
  Earlier controller mount exposed guest-writable CID/receipts; review limitation
  retained with supplemental current-name absence, never replacement receipts.
  New ownerR4 mounts only payload/cache, keeps control files host-private and
  independently checks the original container name after cleanup.
  Torch2.13/cu129, vLLM0.31, Transformers5.17, Triton3.7.1; eager/V2/FA2/Triton-GDN.
  Full-vocabulary R1 refused callable serialization; R2's FP32-only assertion
  rejected native BF16. Deferred async exception reporting masked that first
  error as uncleared pending state, not a proven hook bypass/forward overlap.
  R3 snapshots public `compute_logits` native returns and actual input buffers,
  defers CPU drain, returns the same object and exactly restores hooks/methods.
  No head dtype, arithmetic, async or serialization-security changes. Three
  CPU-only controls pass; both models'48calls/16requests independently audited:
  fresh47–50 uniform/alphabet, two repeats, genuine feedback, all248320 vocabulary
  words/call,11919360BF16 words/23838720rawB per model; exact repeats/source pins/
  foreground-group-container-EOF retirement. Raw08`36350f39`,2b`f0b70f7a`;
  `full-vocabulary-{08,2b}-reviewed-r3.json` are discovery-only acceptance.
  Both genuinely unobserved16-request runs independently match public outputs
  and termination, with exact source/options/retirement verified:
  `unobserved-{08,2b}-reviewed-r1.json`. No plain full-vocabulary/state-bit claim.
  Bounded async transport passes host and independent actual-CUDA native-bit/
  stride/mutation controls:40MiB GPU arena +24MiB minimal snapshots,128MiB pinned
  host; nonblocking producer, independent GPU/host retirement. Both expanded
  captures completed and retired; `expanded-{08,2b}-reviewed-r1.json` audit every
  archived byte (5925722312 /10564249800B), all24 original layer/deferred-add
  boundaries and4032 physical state snapshots/model. Captured valid prefixes
  preserve continuity/repeat bits; live views are disjoint. All320 original text
  parameters associate with actual loaded packing/casts, and parameters/buffers
  match before/after. This producer casts18 original F32 GDN norms/model to BF16;
  native source contracts unchanged. Full vocabulary equals R3, public output/
  termination equals unobserved runs. These expanded captures are not full-reference
  passes: they omit actual context slot mapping, owner-boundary mutable metadata
  and classification inputs; consumer successors below extend that coverage.
  Constructor buffers are not independently regenerated.
  KV layout is head×token×(K256|V256), not a leading K/V axis. Fresh Mamba backing
  is invalid history, not assumed zero. Producer/native CUDA use history3;
  CPU/HIP history4 is separate. Slab padding/plain-internal invariance remain
  unclaimed. At this expanded-capture stage CUPTI was inspected only; later
  standalone lineage diagnostics below do not grant model-wide ABI, native CUDA,
  matched performance or later roadmap acceptance. R1 review found incomplete
  chunk-storage attribution, metadata-reference provenance and lifecycle order,
  not capture corruption. R2 strengthens all three; both actual metadata archives
  and9 adversarial controls pass; both full R2 audits passed. Review then found
  inventory subview order was not linked to archive logical offsets. R3 fixes
  that link and rejects a coordinated descriptor/inventory swap: both metadata
  archives and10 adversaries pass. `expanded-{08,2b}-reviewed-r3.json` rehash both
  unchanged native/vocabulary archives, bind792/1334 chunks and explicitly reuse
  pinned R2 byte/layer/source checks. R1/R2 remain immutable; current scoped
  acceptance is R3, not exhaustive effective-state/reference/native closure.
  Read-only R3 review found no remaining concrete order hole; not reexecution.
  Actual-consumer observer captures KV/context mapping, conv/recurrent arguments,
  gather/mask/scatter and classification CPU/GPU inputs;12 real-Torch CPU controls
  pass. 08 consumerR2 completed48calls/37848records/6873374472B with original
  foreground/group/container/name/EOF retirement; vocabulary/public outputs match.
  Independent08 consumer auditR3 now passes all48 calls/8432 events, actual
  classification/counters/mappings, conv mutation and gather/mask/chunk/scatter
  bytes/order. Earlier audits wrongly treated padded GPU schedules as active CPU
  lists and prompt progress as total decode progress. Source-derived corrections
  check full padded allocations/roles, not weakened expectations;19 adversaries
  pass. `consumer-08-reviewed-r3.json`; failed auditors/logs remain immutable.
  2B consumerR2 failed at step28 after9 public requests; partial5987762129B and
  original cleanup retained. R3 removed duplicate chunk-return copying but failed
  at step1. Both original tracebacks identify host-ring admission, not GPU or
  record-budget exhaustion. Neither failure has a complete archive/contemporaneous
  GPU-after receipt; later idle observations never backfill those omissions.
  GPU retirement was already independent of disk work. Corrected transport splits
  GPU snapshot admission from coordinator-owned host admission/copy; host leases
  retire after raw consumption, record credits after bounded manifest writes.
  Drain acknowledges both GPU and exact host retirement. First failure is latched
  before diagnostics; uncertainty fences/quarantines before logging and survives
  query/close races. No producer waits, async/options/cap changes or extra temporaries.
  Fresh2B R4 completed48calls/38102records/11209912072B; all original foreground/
  group/container/name/EOF retirement independently verified, GPU before/after41MiB.
  Full audit verifies source bytes, all24 layers/4032 states/8432 consumer events,
  exact vocabulary/public outputs, masks/conv/scatter and all transport frontiers.
  `consumer-2b-reviewed-r4.json`;288 real scatter links plus7 adversaries pass.
  GPU transport peak11034368B, host90827008B; final used/padding/pending0, no
  failure/unknown/quarantine. Limits remain40MiB GPU+24MiB minimal/128MiB host.
  Transport controls:24 host scopes/20000 allocator operations/600records;
  actual CUDA9 native-bit/stride/mutation records and3 stalled-writer records.
  Latest `tensor-archive-r6.py` / `expanded-consumer-observation-r7.py` fixes a
  subsequent minimal-error publication race with deterministic interleaving and
  callback-fallback controls. Successful GPU/producer paths are byte-identical;
  reuse physical success evidence explicitly, no model recapture or physical
  uncertainty claim for that delta. Original clean R4 capture remains unchanged.
  `consumer-boundaries-reviewed-r5.json` binds both scoped audits and controls.
  Raw K/V candidateR8 and audit bodyR4 now observe actual entry arguments and
  compare logical page mutation through the existing transport. Both actual
  layouts/24 adversaries and original-once/same-return wrapper controls pass;
  no new model execution, backing-padding or complete effective-readset acceptance.
  Native callback recorder/offline typed lineage/checked ELF decoder assembled
  separately as qualification support. Runtime-compatible build replaces the
  failed host-libc probe; all failed bytes/logs stay. R3 repairs rejected nested
  calls incorrectly popping outer frames;15 native host scopes/400 concurrent
  calls/eight wire adversaries pass. No callback CUDA/GIL/file IO/capacity waits.
  Standalone RTX3060 R3 independently verifies13 primitive cases/launches, three
  public-edge-associated executable images,5544 callback records, original
  foreground/group/container/name/EOF retirement and no inter-case synchronization
  in its driver trace. Cubin-derived extents match eight successful parameter
  queries plus three terminal invalid-index responses;34 metadata/eight query
  adversaries pass. `cuda-parameter-lineage-reviewed-r4.json`. Original CUDA-info
  metadata has two explicitly checked link formats; retain R1's decoder refusal.
  Earlier R2 control staging waits and unload-fixture failure remain recorded.
  Independent constructor regeneration now passes for both source configs:
  `constructors-lineage-reviewed-r3.json`,268435488 fresh original CUDA bytes,
  all30 named buffers/model before/after (25 unique,5 aliases/phase), complete
  fresh archive/source/config and original retirement. Accepted consumer raw-byte
  audits explicitly reused; no observed tensor bytes supplied as constructor input.
  Its24 launches/10 images have typed lineage, but **zero captured arguments**:
  producer-version129 was unsupported. These24 ENTRY gaps are permanent for R3.
  Earlier constructor R1 missing-config-context and R2 enum-check failures stay;
  both precede kernels and lack contemporaneous GPU-after receipts.
  Native argument recorder `cuda-lineage-r6/`, approved-runtime buildR5, now
  supports witnessed123/128/129 metadata, live typed handles, declared host extents,
  packed extra/Ex attributes and explicit unmarked threads.32 native scopes,
  400 concurrent calls,14 actual schemas,166 malformed metadata cases and8 wire
  adversaries pass on CPU; source/binary pins and original retirement inspected.
  Binary`22a8dcaa2bc33f6e96a5bb141c4f60a0631b3ff96999a78d682f9730b8309f5f`.
  Initial native parser refusal remains. No GPU/model run of the new recorder,
  worker bootstrap/event attribution integration or actual GPU argument acceptance.
  Candidate `argument-wire-r1.py` still points to R5 readers; prepare/test an
  explicit successor, not an in-place rewrite of executed capture/audit inputs.
  Paused here by owner; no next campaign launched. Resume combined model-wide
  argument/image observation, effective-state read/write and recurrent-axis proof,
  then native CUDA/serving. Native CUDA history3 already exists; do not impose
  CPU/HIP history4. No aggregate-field/model-ABI/full-reference/native acceptance.
  No retained package found in the inspected readable local/remote scopes;
  five local container housekeeping paths denied.
  Exact2B cubin and original FLA/causal-conv/FlashAttention qualification remain
  unavailable. No CPU substitution or source repin; accepted new discovery is
  not full CUDA reference or legacy-authority acceptance.

### Next end-to-end milestone

- [ ] Extend populated contexts beyond accepted0.8B/2B HIP scopes to remaining
  CUDA/general27B routes; retain full-logit/state truth, cancellation and physical
  ownership at actual extents. The older32K refusal was a pre-streaming capacity result;
  current public2B32K load is admitted; execution is now localized to a reproducible
  >600s first-response performance boundary rather than an indeterminate external kill.
- [ ] Extend/qualify serving concurrency through C1..C64 and general27B/CUDA;
  preserve missing-source/kernel/runtime refusals. Offered C64/active≤8 singleton
  execution is only a baseline, not native-batch acceptance.
- [ ] Measure matched vLLM workloads as each implemented path passes its relevant
  correctness/capacity checks; do not wait for the whole roadmap or batching.
  Match workload/settings/concurrency, report losses and limits. Unqualified
  experiments stay exploratory; no superiority claim without matched measurements.

### Deferred until Fabric and model/context correctness are complete

- [ ] Owner requirement: independently configure queue depth, active admission,
  batch members and per-step token budget; enable genuine continuous batching,
  including all eligible admitted work when it fits. Remove the universal
  eight-session/singleton policy ceiling, not physical/source/kernel safeguards.
  Reuse shared cohorts, original flights/roots and the arbiter. Cross-session
  kernels/state mappings and partial cancellation must work before promotion;
  no metadata-only batching or silent relabeling of serial work. This is queued,
  not part of the current populated-context correctness implementation.

### Current physical checkpoint — 31 Oct

- [x] Exact `.8B` native/reference inputs recovered offline; fresh phase-1
  cached47→50 reference capture and all 1,008 source-window retirements pass
  after selecting the existing explicit 8 GiB reference host profile.
- [x] Signed `2983bb7` replaces ordinary cuBLAS dependency with owned execution;
  exact `.8B` cached47→50, physical lifecycle/capacity and source gates pass.
  The historical private-provider refusal remains intact.
  [Current numerical evidence](../numerics-and-context/TODO.md).
- [ ] Owner30Oct explicitly resumes Qwen ROCm (HIP) on `pvl-x2` independently
  of wider CUDA reference gaps; approved2B/9B/27B model downloads into canonical
  XDG cache are allowed if needed. No subagents, source substitutions, SDK
  downloads or device-privilege changes. Current27B finite source/natural reports
  pass exact full64/fullV/all112-state with supervised exit/retirement in signed
  `825ade8`. Ordinary production/serving and general27B contexts remain open;
  bounded small-model HIP results follow below.
- [ ] Implement ordinary HIP through shared operators/physical owners, not a
  backend flag on the CUDA plan. Declare actual numerical/storage contracts;
  generalize real model geometry beyond24 layers/42 domains for27B. Preserve
  source-priced admission, independent roots, flights and physical retirement.

### Ordinary HIP continuation — 31 Oct

- [ ] Generalize actual geometry/backend execution for27B. Finite27B still
  pins2 positions/112 domains; it is not the ordinary small-model source path.
The former0.8B/2B populated-context continuation is complete in`8ffb511` below;
its1K–16K native/SDK/HTTP acceptance is not reopened by the27B extension.
[Numerics](../numerics-and-context/TODO.md) retains independent evidence.

### Ordinary Qwen execution checkpoint — 27 Oct

- [x] `ad82feb`/`f7ff4f9` add one call-free source-template plan for authenticated
  Qwen3.5 `.8B` and `2B`, retaining the exact source owner/workspace through plan
  and invocation lifetimes. The shared 24-layer schedule has42 state domains,
  chunks<=64 and context<=32768; old captured resident/batch paths refuse it.
- [x] `fe228ab`/`52bfb51` add the complete parameterized GDN prefill/cached
  schedule with explicit transport/state operations and no public second launch
  authority. Configuration/source/ABI remain explicit; source/host checks do not
  establish whole-model numerics.
- [x] Independently complete the interrupted ordinary-primitive review. The
  source-derived primitive series is integrated as
  `ea66b3a`/`68393e5`/`6b4a2ec`/`441fa64`, with RMS overflow/status, scalar ABI,
  alias, theta/KV-layout and CUDA compile/reflection gaps closed. It remains
  unselected and has no backend or launch authority.
- [x] The ordinary non-GDN projection/attention lowerer is integrated through
  the existing physical owner with authenticated tensors, queue/flight,
  status/completion/quarantine and `StateRoot`; the 28-Oct ordinary checkpoint
  below supersedes this earlier open item. No generated packet table,
  prompt/call/node identity or qualification fallback authorizes execution.
- [ ] Qualify `.8B` then `2B` full model, cached continuation, faults, shutdown
  and exact resource fit before enabling an ordinary serving route. Long-context,
  CPU, HIP and Vulkan cells remain independent gates.

### Current owner direction — 26 Oct

- [~] Every existing/future registry target follows the shared
  [correctness policy](../numerics-and-context/CORRECTNESS_POLICY.md): declared
  per-op accuracy, pinned independent task/model quality, separate determinism
  and exact source/state/physical ownership. Registry metadata is no execution
  or model-access authorization; unsupported adapters remain unqualified.
- [ ] Implement/qualify missing full-model/context/backend cells, beginning
  .8B47–50 then genuine long context on CPU/CUDA/ROCm/Vulkan. ROOT coordinates
  exclusively GPT-6.1 Sol xhigh lanes. Older Pi/Astra assignments and performance
  sequence below are superseded. The later30Oct mission resumes independent ROCm
  and correctness-gated timing; older blanket deferrals below are historical.

Historical24Oct: CLI and shared model units are integrated; Pi implements/executes,
Sol coordinates/reviews/merges, Astra designs/reviews architecture and math.
Local source21 shared state-certificate preparation passes the complete1793 CPU
gate, combined strict, five readiness contracts and optimized release build.
Current physical23/full2Bmath and both .8B/2B API/HTTP pass ROOT review;
current .8B/2B C1/C4/C8 singlepass rate AND wall wins are accepted. These
finite scopes do not grant fullmatrix/generalparity. Source20 x2's complete
shared HIP unit passes below. Independent Qwen natural feedback and learned
Gemma PLE hit/transfer coverage remain open; next whole-unit design proceeds in
parallel with local .8B→2B benchmark work. All78 signed commits are complete.
Latest user direction resumes all tracks now: separate Pi Qwen27B/Gemma4/
Vulkan/HIP/queue lanes alongside external C16 correction. C32/C64 follow shared
queue acceptance; physical jobs and quiet timings retain coordinated ownership.

Latest owner merge direction: complete the current Qwen27B/Gemma4/HIP/Vulkan/
queue units to a tested, mergeable checkpoint, assemble and reconcile shared
source, then integrate into main and retire completed checkouts. Keep original
reference roots while current checks use them. Broken source or a draft
controller is not a merge checkpoint; preserve pending physical scopes honestly.


### H/G/V physical checkpoint — 25 Oct pass 3

- [~] Three passes executed on pvl-x2.
  Root causes of passes 1-2 fixed and verified on hardware
  (`06b89da` E0308, `c217c35` V parents, `e6ab074` census,
  `3941a3c` Gemma envelope). Pass 3: builds/admins/binds all PASS;
  h-known-qwen-reload + h-qwen-final-reader-unknown PASS (full
  semantic closures); three real failures preserved
  (h-gemma-feedback-unknown: session-state identity/policy/fence
  assert + `scope closes only between completed proposals`;
  g-resident: parity row-upload fixture contract vs legitimate PLE
  row dedup; v-resident: adapter validator requires a false-permit
  field the producer never emits — physical case itself passed);
  19 cases stopped as dependents. No product defect established
  (qualification-gated paths).

### Current shared source20 hardware checkpoint — 24 Oct

- [~] Qwen natural2-position independent original comparison and Gemma learned
  PLE row-hit/H2D/full-state scope, retaining existing quotas/owners. ROOT reviewed
  Astra's complete next-unit design; two isolated Pi implementation/controller
  preparation lanes active, no GPU/reference execution before review. Qwen old
  teacher capture requires independently verified original fullV/prior/source
  join; otherwise fresh natural reference. Gemma reuses its genuine natural
  matrix and adds an actual-hit full35/fullV comparison plus final-owner scopes.
  No new public
  serving, source21 x2 artifact, general-fit or speed grant from source20 fixture.
- [ ] Gemma PLE twofixture source draft and prepared controller need corrective
  review before merge/physical work. ROOT finds diagnosticD2H exactly1B gate
  instead of positive and regressed dataFD/bounds. Original valid source20
  math/lifetime results unchanged; new all-hit/final-reader scope unexecuted.


### Qwen27B and Gemma4 optimization audit — 24 Oct

- [ ] Close isolated source113 as one checked model unit, then actual x2 source/
  state/fault/lifetime qualification: Qwen full64/all112, Gemma resident20/all35/
  fullV/all15KV and observer-free natural feedback. Grouped isolated CPU/strict
  checks PASS:5strict configurations,907CPU library tests/2comparators,46explicitly
  ignored cases. Exact source113/P1/P2 and original400v4 base remain unchanged;
  contextual410 continuous/compiler reconciliation is reviewed and affected
  strict/166boundary/7compiler-owner checks pass with all jobs closed;21physical
  cases explicitly ignored. Later RMS3/source6 excluded. Gemma's finite actual
  Resident20 and Qwen full64/armed-producer fault results follow below; Qwen's
  final Pending/Snapshot reader fault coverage is now closed on frozen469 below.
  Keep current C8 assembly separate.
- [ ] Reconcile frozen models113/P1 hooks and Gemma final-feedback fix with current
  shared CUDA readiness source, preserve arithmetic/backend boundaries, perform
  affected assembled checks and final complete gate before model merge acceptance.
- [ ] Qwen27: qualify natural and temporal decode/prefill, residency/admitted
  prefetch, packed projections, eligible optimized GEMM/attention/recurrent GDN,
  hybrid prefix checkpoints and serving through shared engine primitives.
  Current native route requires streamed weights and finite teacherfrontiers0/1;
  shared64-lane CPU-order BF16 dot is not TensorCore/BLAS. Preserve source/cast/
  reduction profiles rather than inheriting small-model CUDA permits.
- [ ] Gemma E2B final-reader ownership: source466 review finds Session/Snapshot
  drop `loaded` before final committed feedback's independent12-byte Output
  lease. Native/modules/managed-source guard can retire before a true final
  feedback release refusal. Pending already has safe ordering. Isolated Sol
  fix+fixture unit authorized: place `loaded` after inner+feedback; Session/
  Snapshot × healthy/exact final Output-lease refusal, Weak-only diagnostics and
  original actual service/native/source/quarantine owners. Preserve frozen466,
  completed Qwen P1 and readiness sources. Frozen469 ten-path fix+fixture passes
  grouped6control/4probe/all-target strict checks; independent Sol review and ROOT
  complete source/control/cost/archive review pass. ROOT authorized one bounded
  fresh admin/offlinebuild/four-case unit. Admin33537/offline GPU-free build73520
  CLOSED0; first Session-known28952 FAILED_CLOSED at semantic verifier's exact
  `device_with_six_roots_bytes` formula after native child exited0. Actual groups/
  one-reap/fullEOF/source35FD/cache-parent closure healthy. ROOT and independent
  Sol identify verifier-only omission: greedy12336B+six256B alignment guards
  missing from both exact expected totals; production sums/caps are correct.
  Corrected local verifier6controls PASS; new saved Session-known revalidation
  PASS without GPU replay, original FAILED receipts unchanged. ROOT reviewed
  full225line local collector delta/17pins and authorized remaining3 serial
  native cases, exact-known-error-only/source35/cache/binary/originalowner
  closure required. All4actual scopes now close with corrected local acceptance;
  ROOT independently verifies every report/source/cache/original+reader owner.
  Known:184→0modules/sourcecloseOK/model0/context4GiBdevice+2GiBhost. Fault:
  actual12Bfinalreader refusal precedes native retirement,184modules/617handles
  retained/full20GiBfenced/sourceclose refused. Every full35/30planes/fullV/
  one natural commit; original failed remote collectors and SSH1 remain explicit.
  No Session replay/Rust rebuild/serving or performance grant. Existing source466
  cache reused with only actual publication/activity locks writable; no second
  10GB import. Current11+118path isolated combined8package/alltarget strict and
  189CPU PASS/33explicitphysicalignored; original source/owner/EOF closures pass,
  first controller-only compilerfile cap failure preserved. Current12 differs
  only by test-fixture rustfmt outside118. ROOT now adopted models118 plus the
  source-bound2B cachedB4 unit together:173selected/172effective/46new paths,
  fresh mtimes, original README/lock and all unrelated source preserved. Current13
  has1629full files/492selected; combined strict/20sharedCPU/5ABI-source controls/
  authentic2B CPU inventory/reopen pass. Original excluded-vendor Cargo refusals
  remain failed, not executed vendor-test evidence. Optimized13 CLOSED0 and all
  original19physical scopes/healthy2Btrajectory PASS; original2B same-prior30calls/
  8112sections/fullstate/fullV exact. New2B fault global-vs-flight count mismatch
  is diagnosed; fixture-only15 correction builds, preserving every graph/source/
  fence guard. Current assembled phase and final
  assembled gate still required. Prior.8B measured checkpoint remains source11/12.
  Combined assembly results.
  Four-case report.
  Independent source evidence.
- [ ] Gemma E2B/E4B: dependency-based shared-tail fast prefill, PLE row reuse,
  optimized packed projections and eligible attention, physical SWA reclamation.
  E2B15owners/20shared tail exists; E4B needs24/18 and a new functional route.
  Optional vLLM fast prefill is off by default, not a universal baseline feature.
- [ ] Add functional Gemma E4B and12B routes;12B uses Unified geometry/MM mapping,
  no PLE/shared tail. Extend source/profile contracts before learned qualification.
- [ ] Gemma26B-A4B: learned router/grouped experts/dense+expert composition, then
  admitted expert sharing/hotsets/EP. Gemma31B is dense; qualify its learned dense
  path separately. Reuse the existing single raw K projection for configured
  K=V layers, preserving distinct K/V transforms and state. Select the exact
  optimized-router tie/reduction/scale profile; full-softmax fallback is not an
  identical floating-point schedule. Geometry/analytic contracts alone do not
  implement either learned route.
- [ ] Both families: shared continuous serving/temporal work, paged KV/COW,
  full-domain compatible prefix intersection and graph/capture ownership after
  actual source qualification. Shared target verifier/all-prefix rollback before
  Qwen trained MTP or Gemma assistant/KV sharing/sparse draft vocabulary.
- [ ] Later explicit codec/distributed/MM/LoRA profiles: do not substitute lossy
  FP8/FP4/KV codecs for original BF16 or assume source/hardware eligibility.
  CUDA-only fusion and CDNA/gfx12 AITER are not unconditional gfx1151 gaps;
  current ROCm Triton speculative GDN needs actual eligibility checks. Generic
  MXFP4 registry falls back for dense Linear; DBO rejects relevant hybrid/MM routes.

### Current model/backend checkpoint — 23 Oct

- Owner clarification: Qwen27B/Gemma4 must reuse the established .8B/2B code
  wherever applicable. Lift common allocation/residency/transfer/native ownership,
  model operations and family behavior to their existing shared layers; compose
  those primitives in each model. Before merging, inspect callers and a concrete
  reuse map, remove parallel implementations, and justify remaining specialization
  by actual source layout, numerical contract or necessary optimized kernel path.
  Distinct arithmetic/backend eligibility must not be merged by superficial
  operator similarity. Sol HIGH implements; ROOT reviews/reconciles whole units.
  Actual audit found duplicated family orchestration in27B. Sol extracts one
  substantive HybridDecoder composition consumed by BOTH small-model and27B
  recorders, with shared role groups/bindings/state schema. Packed-vllm delayed
  residual versus separate Torch/BF16 arithmetic remain explicit adapters.
  Astra initial review
  accepts the design; settled source/caller reuse and actual checks remain open.
- Shared physical successor now integrated MAIN/ISO345v3. Required local release
  and both small models' original full source/state/fault/API matrices PASS;
  x2 native3/portable6/rawtransport12 plus corrected shared4 HIP/Vulkan healthy/
  unknown PASS in finite scopes. Healthy source retirement and unknown source
  retention were rerun after fixture-only Oracle lifetime correction; production
  ownership unchanged. Original interrupted-controller/missing local13 proof
  remains explicit; fresh13 replay passed. No new learned large-model/performance
  grant. Qwen27B reachable native+managed facade compiles with Gemma; complete
  single-source qualifier/strict validation in progress. Next Gemma residency
  and multiple-native-set work follows Astra architecture-only review and Sol
  HIGH implementation; final assembled gate remains pending.
- Gemma optimized residency unit active in isolated Sol HIGH assembly, following
  Astra architecture-only design:
  reuse shared authenticated matrices/row transport, cold-select repeated full
  projections and tied embedding/head, widen output-row launches without changing
  full-K arithmetic, normal observer=None before D2H construction, original
  private packet/Ready/state publication. Complete source-shaped cold host/device
  inventory precedes fixed profile selection. PLE selected-row transport remains
  explicit. Implementation/actual numerical/serving/performance acceptance open.
- Shared native/context+Qwen opt-in Conv4 integrated301selected paths. Both small
  Qwen models' required release full physical/state/fault/API scopes and explicit
  streamed2B faults PASS; full isolated gate14 LAST PASS1747Rust/0failed/allchecks.
  Original x2 native3+HIP/Vulkan transport12 also pass their finite scopes only.
  Conv4 transport is not learned27B numerical closure.
- Astra HIGH architecture/design only; Sol HIGH owns implementation. Gemma44v5
  now guarded/fresh-mtime integrated MAIN/ISO343selected paths. Unsafe lowlevel
  source-retention contract has one validated safe facade; source-neutral finite
  HIP policy, full seven-cell/state/lifetime qualifier and shared round probe
  use the original engine/source/flight/publication owners. All parents/donors/
  modes/rootREADME preserved. Original CPU128MiB profile unchanged.
  Actual frozen MAIN314+44 executable on x2 PASS:7source-tokenized prompt cases,
  55completed comparisons/52commits/150rows/all35block boundaries/full262144V/
  all15KV final+prior pairs,46,858,240derived compared words/zero mismatches;
  real private feedback/decoded output, independent sessions/pressure/cancel/
  Ready discard/refusal/restore/reset/source close PASS. Actual shared-round16
  signed-subnormal/tie/cancellation cases and186native modules pass. Fresh
  unknown process:1completed producer/0roots/full16GiB fenced/source-close
  refused; original owners retain until process retirement. Healthy model close
  retains contextdevice4GiB/host2GiB until process exit. Both original local+
  remote source35/group/one-reap/fullEOF closures pass; sampled shared memory is
  not an isolated peak/bound. Three fresh-process ELF hashes differ explicitly.
  Complete actual checkpoint.
  Single1MiB synchronous source transport is a correctness baseline; no serving/
  performance/general HIP permit. Binder316 and the new shared physical-owner
  split were not executed by that proof. Next assembled gate/affected physical
  checks follow the coherent successor; gate16 accepted preceding316 only.
- Qwen27B actual original MKL dispatch identified SSE EXHAynn. Sol's shared Rust
  explicit normal-domain128split-table/non-FMA profile matches the authenticated
  connected H48 cached producer, including both exp calls and all786432state
  words bitexact; legacy2/48decay +5539state negative control preserved. Five
  reviewed paths integrated MAIN/ISO302selected paths with fresh mtimes; CPU/Qwen
  strict and existing operator tests pass. No learned
  model/native/serving/performance grant from this fixture closure. Subsequent
  actual full64 replay3 now PASS: two independent sessions each one INITIAL
  token ID11 then one cached token ID353, all1040original records/240896000float words bitexact, all112
  state domains/fullV/ALL4Conv frames,12position words. Source/archive/owned
  closures, precancel/actualpressure/output-retention/finalhost0/unfenced pass.
  Generic profile/wholemodel/native/serving/performance flags remain false;
  natural feedback, wider contexts and GPU qualification still open. Four
  qualification-example corrections now integrated MAIN/ISO with fresh mtimes,
  preserving exact immutable replay evidence. Full assembled gate15 LAST PASS:
  1752Rust/0failed/89ignored/269suites/allscriptchecks,314sourcepaths/rootREADME
  unchanged.
  Prepared-recipe successor also passes both small models' full CUDA/state/
  fault/API scopes. Latest prepared-binding release1 quiet .8B C1+78.62%/
  C4+26.67%/C8−1.09% remains singlepass; final gate16 PASS1752Rust/0failed/
  89ignored/269suites/allchecks accepted316before Gemma integration.

### Parallel model work — contained integration, 22 Oct

- [ ] Continue Qwen27B/Gemma source/runtime integration independently; merge
  contained completed units promptly. Use pvl-x2 Radeon8060S/gfx1151 ROCm/HIP
  for their GPU qualification/benchmarks; preserve exact HF source identities,
  source-derived complete allocations and full logits/state/cancellation gates.
  Existing remote Ollama GGUF inputs are not approved-HF equivalents. Current
  Vulkan/CUDA parity work is a separate implementation/qualification obligation.
- [ ] Gemma follow-on: qualify tokenizer/ordinary learned route and broader
  prompt/cached geometry plus learned cancellation/state lifecycle through the
  same engine; selected diagnostic exactness alone grants no public route.
- [ ] Independent follow-on units continue while short-HF validation runs:
  Qwen authentic H48/128 GDN producer and full64/112-domain schedule, plus Gemma
  family source-bound CPU completion. Preserve actual source geometry and exact
  numerical limits; unavailable learned arithmetic must not use legacy fallback.
- [ ] Gemma trained Rust execution requires exact learned BF16 arithmetic and
  independent source/state comparison. Payload/tokenizer/original CPU oracle
  now exist; native/serving/performance acceptance remains separate.


### Source-specific optimization backlog — 21 Oct, deferred behind current order

Source details and limits: [independent comparison](../fabric-vnext/PRIOR_ART_AND_REVALIDATION.md).
These are future operators/strategies in the same engine, not payload approval
or model support. Qwen parity/short benchmark/long→dense27B→Gemma remains binding.

- [ ] Dense27B: bind full trained source/state through bounded row/layer windows;
  amortize immutable reads across compatible prompt/request rows, account
  activation spill and genuine upload readiness. MTP metadata/tensors alone
  do not qualify target or drafter runtime; expert hotsets do not sparsify it.
- [ ] Gemma4 variants: source-real PLE, normalization/logit caps, SWA/global
  attention, configured K=V/cross-layer sharing, head256/512 and26B-A4B routing.
  Check graph padding cannot route experts or advance roots. Matching trained
  assistants may share target KV/embedding only under actual architecture maps;
  first qualify target execution and complete branch/precision ownership.
- [ ] Later sparse Qwen: stable finite top-k/tie/block ordering, source-selected
  expert grouping, hyperconnections and deterministic learned PLE lookup lane;
  runtime n-gram proposals are a separate stage. Source-dependent sparse masks
  and reduction/cast profiles cannot be grafted onto ordinary dense attention.
- [ ] Later DeepSeek: exact CSA/HCA/MLA/indexer/compressor/mHC/YOCO/Engram and
  checkpoint-matched DSpark/Markov/confidence contracts; typed dependency/liveness
  proof may eliminate dead prompt work only after every future state read is
  covered. Truncated bounded replay and perturbed sampling are explicit changed
  profiles, not exact defaults. Existing payload acquisition hold persists.
- [ ] Later GLM: distinguish KDA from GDN, MLA/DSA index/open-tail state, mHC and
  own trained MTP/taps. CPU/GPU placement, cached-expert group order and FP16
  prefill must have declared arithmetic; geometry or source names do not prove
  interchangeability. Existing payload/device holds persist.

- [ ] **Independent trained BF16/FLA checkpoint gate:** original
  Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 acquired
  through the existing bounded Rust cache pipeline; independent31-file/
  18-shard full hashes and1199-tensor header/index checks passed.
  Whole-model27B execution remains unqualified; bounded trained operator
  qualifications below do not establish full logits or112 StateRoot domains.
  Genuine original layer0 GDN reference now validates initial chunk64 and true
  cached continuation for teachers11/353,48 value heads and original BF16
  parameters. Plain/observed complete outputs, convolution/recurrent state,
  raw source readsets, full before/after source hashes and original owned
  retirement match. The serializer's V2 stride failure remains preserved;
  V3 raw-bit transport passes12 real PyTorch layouts. This is an independent
  public target. An isolated native composition now passes the authentic H48
  cached slice:804960 input and798720 output words, including the complete
  recurrent state, match independently before/after callers drop. The distinct
  BF16-gamma gated RMS slice also passes61632 intermediate,12288 final and
  24576 retained input words. Source hashes, original ownership, cancellation,
  real pressure and final reservations0 pass; strict/release builds and237
  focused tests pass. These operator changes remain isolated from MAIN;
  initial chunk64, native exp, complete GDN,112-domain state and full inference
  remain unqualified. A separate genuine public reference passes32 pure
  operator cases over16 roles,881856 raw BF16 input/output words, including
  complete248320-row head and17408-column down projection. The isolated
  native wide-role replay now matches all881856 words exactly; real pressure,
  pre-cancel, retained head/source after caller drop and final reservations0
  pass. Strict/release builds and17 source/relocation fixtures pass. External
  probes for other roles do not establish trained producers or full-model
  parity; these changes also remain isolated from MAIN.
  Six actual bounded native-provider startup/lifetime cases pass with the
  provider unloaded. Physical provider allocation/math admission remains open.
  Original
  Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc is now acquired
  by the same bounded Rust pipeline; independent official Git/LFS full12-file
  hashes,632 headers/320 text shapes,596BF16+36F32 tensors pass. Its4.548GB
  shard remains above the default4GiB complete-source guard. Genuine pinned
  official CPU two-profile reference capture now passes archive and owned
  cleanup validation: tokens11/353, four full248320 logits,168 canonical
  domains and60 actual intermediates. Official BF16 loading has617 BF16
  parameters; restoring only36 original F32 tensors gives581 BF16+36 F32.
  The profiles differ in47/49 raw tensors per step despite identical argmax;
  neither establishes Rust2B HF numerical qualification. First capture's
  cleanup-name bug is preserved; the repaired fresh run proves actual nonce
  container absence and process reap. Original Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17 pinned
  Transformers5.17/Torch2.13 CPU captures passed archive validation:
  tokens11,353, full248320 logits/all42 domains, actual layer0 stages.
  Keep official473-BF16 loader and source437-BF16+36-F32 profiles distinct;
  first-token argmax321 vs198. Explicit new CPU64 diagnostic vs source-mixed
  reference remains UNQUALIFIED: embeddings/direct layer0 norms and both
  QKV projections exact; layer0 convolution state exact,41/42 domains still
  differ. Full248320 logits differ214245/214285 words, maxabs .22119140625/
  .1875. First token exposes conv/SiLU signedzero; second exposes GDN state.
  Complete pinned convolution, chunk64/cached recurrent, coefficients and
  gated RMS arithmetic, then original GPU/FLA/state/streaming gates before enabling
  trained HF execution or27B serving. User authorizes required runtime/model
  acquisition/testing; dated source-free slice restrictions below are history.
- [ ] **Next trained reference gate:** qualify exact original HF BF16
  rounding/FLA order and independent source-trained logits/StateRoot;
  then bind the original profile to the existing per-op
  MathematicalBackend/SessionAuthority, with full physical
  device/SSD resource admission. Earlier source-free slices establish no
  full27B logits,112-domain state, native provider admission or GPU support;
  current owner authorization covers the required acquisition and testing.

- [ ] **Following ME-P0 real trained integration:** fuse the
  accepted analytical original source operators into the ONE
  existing forward_token/MathematicalBackend and
  SessionAuthority execution schedule, qualify original HF BF16
  intermediate casts and FLA GDN accuracy, source-trained exact
  full logits and StateRoot, tokenizer, physical mutable-state
  memory accounting, cancellation and device completion. No
  SSD/physical inference claim follows from the diagnostic bridge.

- [ ] **ME-P0 next after diagnostics:** wire the analytically verified
  Qwen original operators into the ONE existing forward-plan and
  TaskDriver/SessionAuthority (no second token loop or state issuer),
  with exact source BF16 intermediate cast and original FLA GDN kernels,
  real trusted tokenizer and full 248320 logits/42-or-more StateRoot
  domains against the pinned checkpoint. Only then begin
  SSD-resident streaming and measured Qwen3.8-27B physical throughput.

- [ ] **ME-P0 next numerical stage:** source-exact original Qwen
  full attention, GDN/MLP, grouped Q/K→V replication, A_log/gate
  transformation and BF16 intermediate numerical schedule using the
  shared original TaskDriver/StateRoot. Qualify tiny independent
  analytic operator/state gates before real approved trained Qwen3.8
  27B original full-vocabulary reference. Measured original Qwen3.5
  2B CPU/GPU end-to-end performance also remains open.

- [ ] **ME-P0 next:** bind source-approved original Qwen3.8 27B
  tensor/index/config and tokenizer to the existing mathematical engine
  with authentic head/axis geometry, strict trained CPU full logits/
  StateRoot, then source-verifiable immutable SSD extents with stable
  leased memory and measured decode/prefill. First finish measured
  Qwen3.5 2B CPU/approved GPU end-to-end performance and
  cancellation/physical readiness. Preserve no model/SDK downloads
  and held device launch policies without explicit authorization.

- [ ] **ACTIVE NEXT: ME-P0 Qwen3.5 2B then Qwen3.8 27B.**
  Begin with original qualified Qwen3.5 .8B/2B CPU and resident GPU
  source/state oracles, inspect release source ownership and exact
  model-2B profiling on the permitted CPU/GPU devices. Keep tests
  bounded to existing 8K context now; 16K/32K extensions remain
  separate numerical gates. Qualify a stable single-model fast path,
  original tokenizer/math/KV/recurrent/StateRoot and actual device
  completion first. Then implement checked immutable source shard leases
  above the present 4GiB executable-source gate and Qwen3.8 27B
  complete trained CPU logits, including SSD streaming and quant-aware
  physical placement. Do not fetch weights or launch held Renoir/gfx90c
  hardware without the corresponding permission and source integrity.
- [ ] **NEXT after Qwen: ME-P1 Gemma4 E2B→26B-A4B→31B**, independently
  source-bind tensors/reference semantics, PLE/MoE/dense quantization
  and trained CPU→GPU correctness before measured throughput
  optimization. **ME-P2 Qwen3.8 Flash-Next** follows with separately
  verified learned n-gram embedding/4B MTP heads, QSA/GDN/MoE and
  explicit Q2/~3.5bpw/Q4 source quant choices (NOT guessed files),
  speculative n-gram as a distinct runtime optimization. Other OSS,
  ASR/TTS/image/video/decision execution and multi-model router remain
  on their own deferred source-real gates.
- [ ] Preserve direct one-model-per-process execution and one
  shared-instance-many-pipelines as **one Rust fabric**; the accepted
  YAML DAG/compiler and extension schemas add no inference backend.
  Latest21Oct owner request authorizes parallel recursive pipeline/profile
  design after independent engine research. It must not delay ME-P0/P1 or
  imply new trained context/media/router execution.

- [ ] Enforce new owner priority: Qwen3.5 .8B regression, Qwen3.5
  2B highest-perf trained CPU/GPU, Qwen3.8 27B with SSD
  streaming/owned shard tensors, Gemma4 E2B, 26B-A4B, dense 31B,
  then Qwen3.8 Flash-Next QSA/GDN/MoE/gated residual/MTP
  and 51B learned n-gram embeddings. Every additional DeepSeek,
  GLM/Muse/Mistral/Llama family has a typed NOT IMPLEMENTED
  source contract until distinct trained CPU and GPU gates pass.
  No subfamily is generalized from metadata-only source support.
- [ ] Treat single-model local GGUF execution and multi-model
  pipeline-qualified execution as two frontends of ONE TaskDriver/
  SourceIdentity/StateRoot fabric. A reusable model instance
  serves multiple routes without another model process or implicit
  source promotion; named replicas/adapters require separate
  physical memory admission.

- [ ] After the accepted source-acquisition v1 cutover, use the existing
  pinned HF index-first path to inspect explicit original Qwen3.8-27B and
  Gemma4 26B-A4B index/config/tokenizer/chat/processor identities
  (see [acquisition v1 handoff](../model-acquisition/README.md)).
  Select an authorized exact revision and admitted local host. Do not treat
  synthetic >51GB transfer-plan tests, public model pages or cached bytes
  as authorization, execution-ready source, or trained CPU parity.
  2026-10-18 tokenless live metadata-only HF source observation resolved
  Qwen3.8-27B to `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`
  (18 shards, 55,586,113,293 selected bytes) and Gemma4-26B-A4B-it
  to `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
  (2 shards, 51,644,338,194 selected bytes); Gemma4 E2B-it commit
  `3e22461f65e89153144f8adb70e3b8c2cc9845a7`
  (1 unsharded safetensors, 10,278,848,001 selected bytes).
  No trained weights downloaded, locally owned, header-audited or
  model-execution-qualified yet.

- [ ] Acquire/bind authorized original config/index/tokenizer/checkpoint identities and choose a capable admitted host. Large BF16 sources exceed current local RAM; current executable source limit stays 4 GiB.
- [ ] Qualify real large (>4GiB) original trained shard payload on an
  authorized capable host using the already verified owned-shard
  implementation from 93a5622; independently measure resident
  allocation/physical RAM pressure and immutable lease lifetime. Next,
  develop the separately admitted SSD streaming extent architecture.
  The bounded source-only synthetic tests do not establish real large
  learned weight loading.
- [ ] Qwen3.8 27B: original HF grouped-head ordering and Q/K replication 16→48, explicit converted-profile permutations, untied head and source-derived norm/RoPE geometry.
- [ ] Gemma E2B/26B: shared GELU/multiply/scale/soft-cap, proportional RoPE, value norm/sliding/shared KV, E2B PLE/doubled FFN and 26B K=V/MoE branches; choose and qualify the exact reference-framework numerical schedule.
- [ ] Qualify actual trained CPU operators/full vocabulary/state/nonzero replay, official tokenization/templates/reasoning/stop behavior, sessions, rollback/checkpoints and resource refusal.
- [ ] Add the same source-bound forward plans and full physical GPU qualification per eligible device, preserving all state/actual-completion/cancellation guarantees.
- [ ] Keep distinct future heavy/hybrid recipes (Qwen Flash-Next, GLM, MiMo and source-defined QSA/MLA/KDA/indexers/hyperconnections), and broaden dense/encoder/pooling/reranking/LoRA support only through independent model/codec/backend gates.
- [ ] Preserve CPU-first family priorities; already-authorized parallel basics do not authorize model/SDK downloads or unsupported whole-model claims.

- [ ] Bind explicit original HF versus converted Qwen source profiles. Conversion permutes grouped/tiled V projections/constants/convolution/output, uses -exp(A_log) and adds1 to non-GDN norms; GDN swish is SiLU while full-attention gating remains sigmoid.
- [ ] Choose and independently qualify Gemma26B reference-framework routing/top-k/reduction/scale placement before production execution. Five analytic test-local routing cases are not trained source parity.

## Committed

### 10 Dec — transient tokenizer host charge and scoped member prefill

- [x] Ingress retains admitted durable prompt Vec/presentation storage;
  worker reserves full original tokenizer scratch only during encoding.
  Validate actual returned capacity; typed deferred scratch refusal.
  All134 engine tests pass. Actual native2B C8 16K cap64, original16GiB
  host/24GiB device, all8 complete, peak8, complete IDs, no refusals,
  same pre/post host reservations. Host-only control8.1672tok/s,
  p95 TTFT58.522644s. No host policy increase.
- [x] Generalize member-axis QK/PV/normalization to bounded query tiles,
  reuse projection packed scratch, one page table. Actual same-shape
  C2 native2B page16 state/readout digests exact at64/128/145/146,
  withheld and following decode. C8 Micro/Short/Standard ABBA all96
  exact, Standard dispatch67901->62117; modest measured rate changes.
- [x] Reject unrestricted Long lowering:5.2867tok/s, TTFT92.747570s,
  two output differences at matching observable histories. Narrow
  multi-query to8Q/2KV and require entire preferred grouped score tile
  fit before table binding; previous path otherwise. Scoped Long
 8.1729tok/s/58.526746s/397642 commands vs406426; all6 matching
  visible histories exact, two different histories/output unmatched.
  No complete cross-shape equivalence proof or six-head multiquery
  qualification. Retain scoped candidate and investigate.
- [x] Remaining gate phases native-ui, acquisition, portable-release
  and tooling passed on resume (tmp/zg-grouped-long/pending-gate.log).
  Original combined run passed first9; final narrowed X2 build and
  scoped Rust check passed. Split validation, not one fresh full run.
  Evidence tmp/zg-paged-prefill and tmp/zg-prompt-lifetime.

### 10 Dec — automatic C8 direct paging and batched member decode

- [x] Select native V2 Qwen2B active8/cohort8 aligned >=16K capacity
  page128/maxappend64 using original R64 plan and cold typed refusal
  fallback. Actual unforced context18432/24GiB health confirms paged,
  all24 Micro/Short/Standard requests exact vs original contiguous.
- [x] Batch single changed-page append using existing member append
  and page-local COW prefix (fallback crossing pages); one shared
  indirect page table and exact native member-axis QK/softmax/PV for
  rows1, compact actual per-member scores, temporal layout per member.
  C8 eligible decode40->5 commands/layer including transfers. Device
  table2304->18432B, original host binding bound/score arena/state
  reserve unchanged. Actual2B C2/4/8 and27B C2 page16 ragged oracle
  exact, full/packet/withheld, temporal and new-page boundaries.
- [x] Fresh unforced C8 page128/context18432/24GiB ABBA selector-only
  vs batched, all96 exact identical width histories: Micro224.7004
  ->226.6570tok/s, Short150.9734->153.6122, Standard cap64
  88.42065->91.41525. Dispatches5202->3690,68689->56659,
  82361->67901. Micro p95 TTFT+7.30%, Short-1.01%, Standard
  flat. Keep measured scoped net benefit. All owned providers retired.
  No new vLLM, no forced cold refusal test. Next prefill batching
  and host tokenizer charge lifetime as above. Evidence and full gate
  in CURRENT_BASELINE / tmp/zg-paged-cohort/.


### 10 Dec — scoped automatic direct HIP paging, actual C8 and six-head

- [x] Remove the inappropriate dense32MiB page metadata cap for direct
  HIP, use original checked backend host reservation; acquire vector/page
  pool metadata and aggregate bindings cold and move to original pools.
  Preserve dense/CUDA staged cap and physical/host limits. Initial C8
  software refusals resolved; no extra resource authority.
- [x] Actual 27B 24Q/4KV R128/page128/context2560/75GiB all three state
  witnesses exact vs accepted contiguous. Physical unknown-completion
  indirect page flight after frontier32 retained/fenced and unpublished.
- [x] Actual2B C8 context18432/24GiB R64 page128 Micro/Short one pair
  all32 exact. Rates222.0376->223.1322 and150.7148->149.9046, identical
  widths. Standard cap64 ABBA all32 exact, same widths91x8/7x4,
  54.8185->89.8322tok/s, p95 TTFT7.084805->3.649975s, both B beat A.
  C8 Long control host budget refusals4/8; no candidate measurement.
- [x] Select qualified 2B R256 singleton native V2 context>=16384
  divisible128, page128/maxappend256; same-region contiguous fallback
  only for cold Resource/Unsupported. Actual unforced CLI paged
  context18432 Long exact 121 output tokens, latency9.798679s,
  rate12.3466tok/s; unaligned16385 contiguous Micro completed.
  Actual state_policy health telemetry. All13 full workspace gate
  phases pass. C8 auto selector follow-up above; no physical CUDA
  or new vLLM comparison. All owned processes retired.
  See CURRENT_BASELINE and tmp/zg-direct-paged-selection{,-v2,-final}/.


### 10 Dec — direct compact HIP paged state, explicit execution checkpoint

- [x] Reuse existing immutable page ownership, partial-page COW, BF16
  append and exact ordered QK/PV (8Q/2KV page16 physical differential
  exact at five successive frontiers15/18/32/33/128).
- [x] Integrate direct page pool admission, per-flight aggregate bindings,
  original private Ready publication and actual singleton/ragged execution.
  Native direct HIP omits contiguous staging; CUDA staged path remains
  distinct. Explicit policy only, per-node observation unsupported.
- [x] X2 actual 2B BF16 R256/page128/context18432/24GiB exact Short122
  and Long16386 state/logits/following decode; context512 ragged C2/4/8
  exact, withheld and full/packet pass. Source/GPU gates final v4 pass.
  Model device +2304B, unchanged root reserve, host upper+15966208B.
- [x] HTTP telemetry corrected for absent staging pool and prefix eligibility
  limited to CUDA. Actual C1 exact Micro/Short A/B and Long ABBA:
  Long8.66895->12.1299 tok/s (+39.92%), latency13.956886->9.973728s,
  TTFT6.500979->6.657510s, dispatches175457->177689. All eight requests
  exact complete IDs/hashes/usage/finish, providers retired. No new vLLM.
  Artifacts in tmp/zg-direct-compact-integration/ and prior operator
  artifacts tmp/zg-direct-compact-pages/. Explicit path only; full
  assembled gate and automatic selection remain X2-07 work above.

### `d16f096` — explicit HIP total budget and resident comparison

- [x] Thread an explicit total-device budget through source admission, native
  context/cache, physical service and the existing shared serving adapter.
  Approximately75GiB total, including4GiB context; retain16GiB host. No changed
  historical defaults, numerical profile, source pins or recovery permissions.
- Implemented `HipSourceBudget`, explicit source preflight/load and
  `ModelLoadRequest::QwenHipWithBudget` through the existing owners.75GiB includes
  4GiB context;71GiB remainder includes native cache, weights, roots and workspace.
  Default API/24GiB total/64GiB physical admission remain unchanged.
- Initial controls:3 budget/placement tests and production HIP/SDK/Gemma-HIP
  strict checks pass;16 original physical/native/foreign-owner controls also pass.
  R1 exposed legacy-wrapper feature gating, fixed without enabling qualification
  in production. Mixed checkR3 uses the approved CUDA SDK path (R2's copied path
  typo preserved). Frozen SDK`9009f874` is qualification-free; diagnostic`57376b34`.
  No large-CUDA numerical acceptance implied.
- Authoritative correction: `ResidentPhysical::new_with_native_context` partitions
  context from the original provider envelope. Legacy `ResidentText` envelope is
  24GiB TOTAL (20GiB model remainder +4GiB context), with64GiB physical-admission
  ceiling. Earlier24+4 narrative was inaccurate; preserve original receipts and
  timings, but do not use that narrative as resource accounting.
- [x] Verify resident C1 and the unchanged66-call source/state reference; original
  invocation/binaries/nonces, per-case EOF/reap/group and device retirement joined.
  `qwen-rocm-benchmark-3gteresx/budget-c1-reviewed-r1b.json`; initial auditR1 missed
  the exact libtest prefix, preserved and fixed in a fresh auditor, not by changing
  outputs/references.66 calls,3137737728 state/logit words +611450880 KV-tail words,
  zero mismatches; source/ref unchanged, independent roots and genuine feedback.
- Actual source:53786705920B weights resident. Live total envelope80530636800B
  includes4294967296B context; model/native/root/workspace remainder76235669504B.
  Original resident ledger62502630529B includes opaque native charges; it is NOT
  measured VRAM. Observed C1 device peak56445587456B (~52.57GiB), returned to the
  original274448384B baseline. Host policy16GiB, cgroup12GiB RAM+8GiB swap.
- C1:5517.731/5512.832ms (mean5515.281ms),0.543943outputtok/s; load189657.308ms.
  Historical streamed mean241346.590ms →43.76x latency ratio; retained vLLM
  mean779.270ms →native7.08x slower. Historical contrast, NOT controlled ABBA.
  Native raw-text SDK/full-logit host sampling/CPU-source arithmetic differs from
  stock ROCm token-ID API/arithmetic.75GiB cap vs~74.88GiB baseline, actual usage
  differs; active8 and physical batch1. No full qualification/vendor parity claim.
- [x] Offered C1/4/8/16/32/64 completes with unchanged production SDK binary;
  all375 requests/1125 output IDs (250 timed requests) match. All original scopes
  independently retired: matching binaries/nonces/invocations, no signals, reaped
  children, absent groups/cgroups, closed writers/EOF, KFD empty/busy0.
  `budget-populations-reviewed-r2b.json`; R2b clarifies “two timed waves”, retaining
  R2's correct measurements. PopulationR2 starts only after accepted C1/stateR1.
- Output tok/s (47-input/3-output; one warmup +two timed waves per offered count):

  | Offered | Native HIP | Retained ROCm vLLM |
  |---:|---:|---:|
  |1|0.543943|3.849756|
  |4|0.542490|7.183117|
  |8|0.537208|9.248896|
  |16|0.534479|10.742837|
  |32|0.531398|11.720846|
  |64|0.529817|12.071477|

- Native active limit8, actual physical batch1 throughout; no fused throughput
  scaling. C64 baseline22.78x faster. Population device peak58989559808B
  (~54.94GiB), back to274448384B; startup189504.319ms separate from timing.
  Resident buffers/native opaque ledger/75GiB reservation/measured device use
  remain distinct. Diagnostic label corrected to `resident_ledger_bytes` after
  review; original frozen logs retain their old label, no arithmetic/allocation
  change. Affected strict example check passes.
- [x] Final isolated/offline `scripts/check.sh` runs last and passes:2360 Rust
  passes/0 failures/101 ignored across309 suites;17 Python suites/182 cases.
  `budget-final-gate-r1.log`; separate19 accounting/owner controls and physical
  source/population scopes above. No new source/fault/serving claims from CPU gate.
- Signed checkpoint`d16f096` (signatureG), no push. `qualification=false`,
  `full_reference_acceptance=false`; HTTP504 and populated1K/2K closure remain
  separate. No new download, recovery, subagents or push.

### `4f1e827` — shared source geometry, CUDA composition and serving

- Source geometry retained through the facade; backend layout/state/alias counts
  derive from typed operators. Attention, rotary and KV extents use actual heads.
- Grouped GDN composes existing16-head leaves with word-exact gather/scatter;
  direct16/16 path retained. A_log supports exact BF16→F32 widening; dt_bias stays
  BF16 per executable ABI. This is a new transport domain, not accepted evidence.
- Resident/streamed matrix bindings share authenticated sources. Admission can
  select one bounded page; strided GEMM keeps full-projection reduction selection.
  Streamed calls retain the original flight through completion/candidate discard.
- Isolated facade/test compilation passed (`composable-cuda-check-r4.log`,42.04s).
  Earlier API errors retained; R2 was intentionally stopped by owner to raise
  Cargo parallelism. Current default8 build jobs; runtime/test limits unchanged.
  25 focused host checks passed;2 physical tests remained ignored. The initial
  serial-transport filter matched zero tests; enabling the existing test support
  for CUDA produced6 executed page/cache/charge passes. Strict R1 found a kernel
  `is_multiple_of` lint; corrected using the supported CubeCL operation.
  Shared GPU and facade/test strict checks then passed with `-D warnings`
  (`composable-cuda-strict-r2.log`). Subsequent physical results below; the final
  assembled gate and wider qualification remain. No new performance claim.
- [x] Reader preallocation debt repaired: regular-file size checked before fallible
  allocation; exact read plus EOF growth probe. Review/reference JSON and32MiB
  state manifest use the same bound. Exact/oversize/sparse/hash controls pass
  (`reference-bounds-r1.log`); original reference pins unchanged.
- [x] Fresh release composition R2 passes both48-call resident trajectories and
  both3-call streamed trajectories (47-row prefill + two nonzero-state decodes).
  Streaming uses512MiB provider capacity, not a512MiB total-GPU claim. All248320
  vocabulary words and42 state domains/call match unchanged references exactly:
  102 calls/25328640 vocabulary words, zero logit/state mismatches. Original
  invocation/group/EOF/GPU retirement verified separately for every scope.
  `composition-{resident,streamed}-{08,2b}-r2/`, `composable-small-results-r2.json`;
  frozen binary`9a67353f`. Diagnostic evidence, not full serving qualification.
- First streamed2B scope failed before its first result; original failed scope
  and successful process/GPU retirement retained.85-column pages exposed a
  four-byte binding-alignment assumption at BF16 output byte170. GEMM now declares
  natural two-byte alignment; other pinned kernels retain four-byte checks.
  Alignment participates in ABI identity; exact extent/service checks remain.
  Diagnostic helper now reports initiating and shutdown errors separately.
  Seven pinned-kernel host controls, shared GPU/facade strict checks and the fresh
  release build pass (`composition-align-r2.log`); all four successor scopes pass.
- [x] Reuse the existing source-call session/root/readback/publication owner for
  production CUDA. Shared `qwen_source` adapter serves both backends; public
  `ModelLoadRequest::QwenCuda`, `QwenSourceProfile`, compatible `QwenHipProfile`.
  Raw text only; aliases cannot bypass chat refusal. Admission prices all
  `2*max_sessions+2` roots before resident/streamed placement. Original source owner
  survives uncertain cold initialization; retained calls finish before discard.
- [x] Eight small-model public scopes pass:0.8B/2B × resident/streamed × SDK/HTTP.
  Unchanged47-token/3-output reference; independent sessions/roots, shared aliases,
  chat refusal, SDK cancel/replay, HTTP JSON/SSE/disconnect/replay and final-reader
  source lifetime. Worker active limit2; physical batch1, not fused batching.
  Model/namespace retirement leaves the intended process-retained compiler
  reservations:512MiB device/384MiB host. Every original log and invocation,
  group/reap/EOF/GPU boundary inspected independently. R7 binary`3987e38b`;
  `composition-serving-results-r2.json`. No full-reference/performance claim.
- [x] Four streamed lifecycle scopes pass:0.8B actual-page cancellation/completed
  discard/replay and unknown-completion quarantine;2B normal state/restore and
  one-byte-provider prelaunch refusal. Unknown retains282 quarantined owners/
  89293157 bytes; peer reuse refused, no recovery. Original retirement verified.
  `composition-semantic-batch-r1.log` retains these passes and separate failures.
- Preserve failed scopes: first page-cut test never suspended after real launch;
  a diagnostic-only yield now cuts after queued consumers, before completion.
  Cancellation must return its exact expected error. Initial0.8B SDK scopes lacked
  the canonical snapshot; existing approved local bytes were subsequently imported
  through CacheStore, no download/repin. First HTTP launcher had a `Path` NameError
  before invocation; no HTTP execution/retirement claim for that empty scope.
- [x] Qualification-free CUDA serving build, strict facade/GPU tests and three
  root-accounting controls pass. HIP-only/mixed-feature strict checks plus six
  page/cache/charge controls and one source-call refusal control pass; no new HIP
  physical campaign. `composition-checks-build-r7.log`,
  `composition-shared-features-r1.log`.
- Large CUDA R1 refused a stale sharded-source routing guard; R2 refused core GDN
  parameter storage before inference. Both failures/retirement remain. Source
  routing now preserves the approved inventory; core accepts authentic BF16/F32
  A_log/norm storage for both arithmetic contracts, retaining BF16-only dt_bias,
  exact source/shape/bytes and F16 rejection. Backend conversion stays explicit;
  storage permission is not vendor parity. Core/large-plan regressions, strict
  checks and R8 release build pass (`composition-checks-build-r8.log`).
- [x] R8 binary`81ffe668`: approved large-source composition smoke passes genuine
  47-row prefill and feedback at48/49; IDs343/288/830,112 populated finite state
  domains, exact immutable-prior digests and clean shutdown/original retirement.
  Load83648ms; calls115707/110039/110078ms, not a performance qualification.
  `composition-large-tail-results-r3.json`. This is not full27B accuracy acceptance:
  CPU-reference logit NMSE0.124241/0.090048/0.043837, maxabs9.34375/5.494141/4.570313.
  Different declared arithmetic profiles; no distribution bound or vendor parity
  inferred from matching IDs. Grouped transport executes; numerical scope stays
  explicit, `qualification=false`, `full_reference_acceptance=false`.
- [x] Public generic `run` and65-token (64+1) chunk-tail independent replay pass
  for0.8B resident/2B streamed on R8, including normal serving retirement. Tail
  replay has no independent numerical reference;47-token checks retain theirs.
- [x] Complete isolated final gate R2 passes:2360 Rust passes/0 failures/101 ignored
  across309 suites;17 Python suites/182 cases. `composition-final-gate-r2.log`.
  GPU feature/physical results are the separate scopes above, not inferred from
  this CPU workspace gate. R1 formatting failure retained; only the owned
  `head_tile` declaration ordering changed before R2.
- [x] Signed checkpoint`4f1e827` (signatureG); only reviewed owned paths.
  User AGENTS and root README preserved; no push.
- Keep backend capabilities reusable for Gemma/DeepSeek/Mistral; source family
  semantics stay in model crates. Concrete prepared types/static dispatch;
  no per-size engine or speculative universal framework. HIP follows CUDA.

### `a57590e` — CUDA output-reduction repair

- [x] Preserve the original sliced-K/ordered accumulation boundary at
 three-quarter occupancy of a64-row output tile. Shared typed role/shape rule;
 no prompt IDs, testcase ordinals, value patches or public capability change.
- [x] Assembled-tree0.8B/2B each pass48 genuine calls against unchanged accepted
 references:11919360 vocabulary words/model, all42 populated state domains/call,
 native feedback/frontiers and two repeats. Original invocation/group/EOF/device
 retirement independently checked. `native-output-fix-{08,2b}-r1/`, binary`ac3b55e3`.
- [x] Eight real-operand projection regressions, arithmetic host assertion and
 strict CUDA consumer check pass. Complete gate `output-fix-final-gate-r2.log` passes;
 no production changes followed that gate. First formatting/lint failures retained.
- Typed original executable joins and associated SASS establish the accumulation
 chains; unsupported-schema ENTRY argument gaps remain. No serving/full-reference
 or matched-performance grant. Extra operator capture failed later and was not
 adopted as a replacement reference. Broader diagnostic helper remains uncommitted.

### `b9d8355` — authenticated source-window reuse

- [x] Reuse already authenticated chunk spans for adjacent tensor windows;
 4MiB maximum entry, unchanged8MiB cache cap, source-stamp checks and prepaid
 ownership. Outstanding readers retain their charge after eviction.
- [x] 30 source integration tests; current-tree isolated final gate passes:
 2360Rust passes/0failures/101ignored/309suites;17Python suites/182cases/10skips.
 Evidence: `qwen-cuda-regeneration-tDW0EJ1I/output-fix-final-gate-r2.log`.
- 27B HTTP improvement remains unmeasured: staged successor is blocked by the
 unchanged12GiB x2 available-memory guard. No model/serving qualification grant.

### `8ffb511` — populated Qwen HIP serving

- [x] Original0.8B/2B multi-row and16K parity: R28 accepts both66-call schedules
  (873649152/939144192words) and both516-call trajectories (955163648/956867584
  float words;128133120digest/448512tail words each),0mismatches. Original
  feedback/source/native retirement and exact physical cleanup verified.
- [x] R29 audit accepts26/26: SDK1K–16K completion/cancel/replay,16K HTTP
  JSON/SSE/disconnect/replay,32K pre-native refusal. Both16K SDK cancellations
  observed once,7tokens/49150model-token steps. Every original final reader passes;
  actual binaries, receipt and executed scripts authenticated. HTTP180s/SDK1200s
  unchanged. No repeated matrix after the monitor stopped.
- [x] R29 physical terminal is an explicit later observation of the SAME successful
  invocation. Missing contemporaneous terminal receipt/supervision gap retained,
  separately from verified per-case semantics/readers. Original capture and R12
  precheck limitations remain explicit.
- [x] Twenty small-context population cases: offeredC1..C64, active≤8, singleton.
  Profile/transport context checks and raw-text-only chat refusal preserved.
  32K refusal is not inference; prompt/head-row grouping is not native batching.
- [x] Source-exact trig/digest coverage, bounded attention/RMS work and priced
  scratch, weight-local traversal, integer status tree. Full-call PV, original
  reductions/BF16/+0, caps, roots, flights, source seals and arbiter unchanged.
  RejectedR26 tiling removed; no matched performance claim.
- [x] Final isolated gateR2:2350Rust/0failed/101ignored;309suites including74empty;
  17Python suites/182cases/10skips. Combined HIP gate exposed stale RMS preparation
  arguments in a separate consumer; corrected without changing qualified kernels.
  Numerical/physical acceptance is separate from the host gate.
- [x] [Qualification history and retained failures](../../archive/2026-q4/plans/populated-hip-serving/TODO.md).
  External evidence remains under XDG state `qwen-context-serving-8SXpaZGt`.


### `bb400c4` — ordinary multi-row HIP SDK

- [x] Connect original `SourceInvocation`/`SourceOperatorTemplate` recording to
  the actual CPU-source contract, full4 convolution history, padded GDN chunks,
  full-call attention contraction and existing physical/session owners. No
  position-body catalogue or cached-one substitute for genuine chunk execution.
- [x] Confirm retained two-model original66-call references: fresh47/48/49/50 and
  uniform/ragged512→514, full logits/layers/state; hashes unchanged. No recapture.
- [x] Independent original F.linear49 cases: existing AVX2 dot matches20,674 BF16
  output words, including cancellation-sensitive rows and scalar tails. CPU row
  primitive and three focused tests pass. Operator evidence only, not model/HIP.
- [x] CPU full-call arithmetic matches unchanged original source:
  - Conv4:12 cold/continued cases,2,831,232 exact words, complete four-word cache.
  - Attention:20 cases,4,024,472 exact words; genuine multi-query causal calls and
    actual populated contraction lengths through32K. Operator evidence only.
  - Complete synthetic GDN layers:6 actual original forward calls,4,413,632
    exact words. Rust projections → Conv4 → chunk/cached recurrence → norm/gate →
    output projection; later calls consume actual Rust prior outputs, never
    expected states. Rows47→1→17→1 and64→1; heads16/48, mixed norm codecs.
  - Reference containers terminated/removed; parameters and inputs unchanged.
- [x] Same source seal/traversal/`ForwardPlan` now records a distinct CPU-source
  contract and MKL exp identity, preserving CUDA spellings/behavior. Core9 and
  model4 tests passed; CPU101 passed/12 ignored, plus the new masking/cancel/
  extent regression and exact Conv4/attention/GDN follow-up. These establish metadata/math,
  not native execution. Explicit cached-one declarations cannot become chunks.
- [x] Qualify the assembled native resident body. `source_call` now connects
  multi-row projection, complete Conv4, chunk/cached GDN, full-call attention,
  residual/RMS/rotary and last-row full-vocabulary readout. It traverses the
  original sealed plan through `ResidentModel`/`ResidentSession`/
  `PreparedInference`, native sets, ResourceArbiter, root pool and publication.
  No separate scheduler, publisher, position-body catalogue or repeated decode
  substitute. Shared recurrence/activation/parameter uploads were extracted,
  not duplicated. Whole-call sigmoid preserves vector/scalar-tail selection.
  Submitted CPU-contract calls complete before cancellation discards publication.
- [x] Validate original-flight observation and trained-call consumer. Completed
  producer frames use the existing bounded source-priced checkpoint. Diagnostic
  mapping reads actual residual-add producers for all24 layer outputs; no host
  reconstruction. The new test-support reader authenticates the retained66-call
  archives; `qwen_source_calls_hip` uses original resident execution, two
  interleaved roots and actual-logit feedback. Initial-root/unused-KV zero
  controls and position metadata stay separate from trained float comparisons.
  Last-row/full-vocabulary readout matches the original capture; no policy change.
- Host diagnostics pass: assembled HIP library/all-target strict check; both
  new/old source examples strict; CUDA all-target strict; two native helper
  geometry tests (one each, no ignored/empty suite). Both real models authenticate
  all66 calls/7,608 records, materialize every original invocation and derive the
  native layout at capacity514 with six roots. No GPU initialization/execution.
  - `.8B`: weights1,503,789,056B/workspace32,588,032B;
    model upper11,399,708,928B/physical upper15,694,676,224B.
  - `2B`: weights3,762,552,832B/workspace34,033,920B;
    model upper13,659,918,592B/physical upper17,954,885,888B.
  - Both: root33,275,904B; physical upper includes original4GiB context.
  - `source-call-host-r3.log` passes. R1 preserved2B's source-seal refusal:
    diagnostic reused a4MiB loader; the original seal requires1MiB. New caller
    selects1MiB; existing loader defaults and source guards stay unchanged.
  - Original one-MiB native catalogue admission preserved after review caught
    an incorrect caller reservation. Compilation/lint/API failures retained;
    HIP unwired and CUDA observer-only warnings resolved without lint suppression.
  These host preflights authenticate data, not native outputs. Later numerical,
  SDK and lifetime evidence is scoped below.
- Source lifetime integration (physical qualification below):
  - `SourceCallModel/Session/Pending/Snapshot/Readback` retain the same original
    resident objects. Private inner access prevents unpriced reader escape;
    immutable readback access keeps the actual Vec and reservation together.
  - Reserve32MiB before original invocation materialization/control/readback;
    64KiB model/session/snapshot controls. Snapshot clones share one allocation
    and reservation; reads reserve4×root+64KiB. Root initialization keeps its
    existing3×root charge; conservative host preflight now includes both.
    Configured session count is a nonblocking permit bound before allocation.
  - Same source/model/host guards retained on actual initialization, forward,
    snapshot-read flights and uncertainty. Reset/restore/commit use the original
    methods/authority; no second publisher. Source shutdown refuses live readers.
  - Proven prelaunch capacity/cancel differ from completed private Ready;
    cancellation at commit discards with actual completion metrics. Submitted
    failures stay fatal even with cancellation-looking errors. CUDA cancellation
    checks unchanged.
  - `source-call-ownership-r2.log`: HIP all-target, source example, CUDA
    all-target and minimal HIP strict pass; one nonempty prelaunch/submitted
    classification test passes. R1 large-enum lint retained; Pending boxes its
    original prepared value under the existing call charge. R3 HIP/all-target
    and source-example strict pass after final session limits, conservative host
    estimate and directly retained guard cleanup.
- Runtime source feature extracted; strict/dependency checks:
  - GPU `hip-source` depends on HIP + original artifact cache only;
    `qwen-source-qualification` depends on it, never the reverse. Normal/build
    dependency closure contains no CPU/model crates or qualification feature.
  - Shared arithmetic, resident matrices/parameters/pages, root pools and native
    context/cache ownership compile independently. Finite source bodies,
    portable/model harnesses, matrix fault cuts/row probes and diagnostic kernel
    injection remain explicitly diagnostic; no warning suppression added.
  - Weak original native/service observation moved to `source_native_probe`;
    runtime + hardware probe does not require finite source/fault orchestration.
    Legacy root exports and original cold/warm/environment/owner guards retained.
  - Ordinary-only builds omit successful native kernel/code/config telemetry.
    Actual native host/device inventory is checked against the original bound;
    call termination uses the original page `finish` guard/actor (serial `None`
    remains the same construction). Physical evidence is scoped below.
  - `runtime-feature-strict-r3`: runtime-only all-target strict passes; R5:
    runtime+weak probe all-target and runtime+CUDA+Vulkan library strict pass;
    R6: three shared-HIP/source example consumers and CUDA all-target strict
    pass; normal/build dependency tree inspected. R1–R5 failed scopes retained,
    including missing cache binding, diagnostic reachability and moved-state
    import; no native launch or float comparison in these checks.
- Canonical source/SDK integration; initial host checks:
  - Facade `qwen35-hip` + `ModelLoadRequest::QwenHip` use the existing registry,
    `Router::with_executor` and worker. One cold source,1..16 aliases, active1..8,
    context512..32768 subject to actual backend admission. Raw text only; chat,
    warm reconfiguration and native cross-session cohorts are not enabled.
  - Original CUDA verifier/held descriptor/inventory code moved to shared
    `qwen35_source`; legacy directory receipt, exact source membership/SHA,
    source limits and CUDA seal preserved. Canonical input uses actual
    `SnapshotLease` descriptors/digest/provenance; no reopen/import/acquisition.
    Same original family owner/seal/plan; tokenizer uses the already held bytes.
  - `ServingHost::from_process_admission` borrows the original16GiB system-RAM
    arbiter/key, not another wallet. Real64MiB source/cache/plan control follows
    source/native/tokenizer readers; tokenizer bootstrap/constructor/retained
    guards remain original. Device/root/call reservations remain library-owned.
    Diagnostics leave unobserved backend/source host subdivisions null.
  - Source executor keeps actual-logit feedback bound to its committed root,
    explicitly selects Decode for initialized single-row prompt tails, and uses
    genuine chunks up to64. Core finite greedy preserves first numeric ties and
    signed-zero bits. Same primitive used by the source trajectory diagnostic.
    Completed discard counts actual work without publication; submitted errors
    remain fatal. The closing shared worker invokes original native shutdown
    after active states retire; join observes that outcome.
  - `source-sdk-assembly-r3`: runtime-only/no-default facade all-target strict,
    combined HIP+legacy CUDA and CUDA-only library strict pass. Core greedy1,
    original host-domain1, source adapter4 tests pass; four filtered engine
    integration suites are empty, not additional evidence. Canonical2B host
    test separately enabled: real source/tokenizer/plan/preflight, last tokenizer
    reader retains cache/source/credit, final host returns to bootstrap baseline.
    No GPU execution or mathematical comparison in this test.
  - `source-sdk-public-host-r1`: public SDK refusal/limit/lifecycle registration
    test1 and target strict pass. Runtime normal/build dependency tree has no
    CPU/qualification edge. R1 vocabulary type and R2 borrowed-str/unused
    directory-helper failures retained; no warning suppression.
- Trained ordinary native calls pass on approved x2/gfx1151: both models66calls/
  7608records, capacity514, true47/48/49/50/64/17-row chunks and cached decode,
  all24layers/full248320 vocabulary/all42state domains (48physical planes).
  Actual feedback, two independent roots, uniform/ragged512→514 exact. Float
  words:0.8B873,649,152;2B939,144,192. Per model separate controls:99,827,712
  initial-zero words,206,512,128 unused-KV-tail words,7380position metadata words.
  Every case/extent/count independently checked against the original manifest;
  no reference recapture or repinning. Known retirement releases95/90 original
  modules, leaves resident bytes0 and original4GiB context/unfenced.
  - Evidence `native-results-r4`/`native-calls-r4-08-verified.json` and
    `native-results-r5`/`native-calls-r5-2b-verified.json` under the multi-row run.
    R4 model exits0; immediate sampled-utilization guard stops its supervisor
    before2B, later verified idle/KFD empty/MainPID0/empty cgroup. R5 contains
    only2B (no redundant0.8 replay), exits0 with terminal ownership verified.
  - R1 protected-process-FD guard, R2 stale Python PATH and R3 noclobber lock
    setup failures retained; no model executed in these scopes. Readable KFD
    process inventory supplies authoritative idle ownership without privileges;
    unrelated descriptor-forwarding service remains untouched. Retrieval banner
    parse failure retained; corrected retrieval checks exact sizes/digests.
- Public SDK native qualification exposed two integration gaps; fixes assembled:
  - SDK R1: finite wave guard correctly rejects context514. Adapter now selects
    existing sequential/fair worker with original64-row prefill, not enlarged
    wave limits or a new scheduler. Runtime-only all-target strict passes.
  - SDK R2: actual token arrives, but sequential presentation drops supplied
    GPU publication metadata. Shared `accept_observed` now preserves the
    original observation and counts actual presented tokens; CPU compatibility
    and backpressure remain unchanged. Engine strict + regression pass;85 other
    router tests already pass. Initial regression fixture47/7 error retained.
  - New runtime-only `tests/qwen_hip_sdk.rs`: approved manifest-pinned IDs,
    aliases/independent roots, public generic run,65-row prompt tail replay,
    disconnect/cancel and native/host/tokenizer final-reader checks. All four
    fresh native cases now pass: both models × complete/disconnect. Exact pinned
    IDs, generic run, independent alias sessions, prompt-tail replay, native4GiB
    context/unfenced and last tokenizer/source/cache/host reader assertions pass.
    Runtime-only binary; no qualification execution dependency. Native SDK R1/R2
    failures retained. R3's first completion passed; immediate KFD retirement
    sampling stopped its batch supervisor, not the test. Remaining three cells
    passed in fresh R4 processes, without repeating the successful first cell.
    All four logs inspected; terminal KFD/cgroups empty/GPU idle. Evidence:
    `native-results-sdkbatch-r3` and `native-results-sdk-{08-disconnect,2b-complete,2b-disconnect}-r4`.
- Observer-free/state/lifecycle native batch accepted, both models:
  - All66 original calls/model:450,794,496 exact post-commit state/full-logit
    words/model; all42domains/48planes, independent sessions and actual feedback.
    Original typed snapshot readers separately check114,647,040 KV-tail words.
    No per-layer observer or reconstructed feedback; observed trajectory evidence
    above remains unchanged and was not repeated.
  - Healthy controls: prelaunch capacity/cancel, session limit, cross-session
    refusals, submitted cancellation → known completed discard with1862dispatches,
    snapshot clone charging/restore/reset/replay and independent roots pass.
  - Original final session/snapshot/pending readers: actual lease release before
    native retirement, known/fault pairs. Immutable inference/snapshot readbacks
    retain model/native/source until the actual final reader. Known paths leave
    native/resident0, device4GiB, host2GiB +64MiB reference support, unfenced.
    Release faults retain95/90 original modules,543/539 handles, source/cache
    and24GiB device fence; physical peer admission refused.
  - Unknown completion:495/491 submitted handles,1pending event,543/539 retained
    handles and completion owners; unchanged published roots, peer/reset/read
    refusal, original native/source/cache/charges retained after caller drops.
    Pre-fault5,449,728 state words exact/model. Post-fault device state and pending
    outputs unavailable, not numerical comparisons or recovery evidence.
  - R1:20cases pass; two unknown diagnostics incorrectly attempted a post-fence
    GPU read. Original native policy correctly refused. Removed only that new
    diagnostic path; R2 asserts the original snapshot fence refusal and both
    unknown cases pass. No production fence relaxation; no passed case repeated.
    Every case/count/cleanup independently inspected; terminal KFD/cgroups empty,
    GPU idle. Evidence: `native-results-state-lifecycle-r{1,2}` and
    `state-lifecycle-verified-r{1,2}.json`. Earlier compile/lint failures retained.
  - Affected bare HIP-source+hardware, CUDA+hardware and runtime-only SDK strict
    checks pass. Diagnostic support remains outside the production dependency
    closure; no native arithmetic, source pins or accepted trajectories changed.
- [x] Final complete isolated `scripts/check.sh` passes:2348Rust passes,0failures,
  101ignored,309suites including74empty;17Python suites/182cases/10skips.
  Two existing unused HIP probe-hook warnings remain in the Vulkan-peer compile
  scope; no suppression or runtime change. `final-checkpoint-gate-r1.log` and
  `final-checkpoint-gate-summary-r1.json` retain the complete result.
- [x] Land signed`bb400c4`; signature verified G with the expected key. No push.
  Next larger milestone: populated contexts/serving concurrency, then matched
  performance; no Fabric reopening or per-helper acceptance cycles.
  Run-local evidence: XDG state `abird/zerogravity/qwen-multirow-4DkQcm4c/`.

### `e2559b6` — original-source native chunk GDN

- [x] Shared GPU chunk arithmetic and a test-only original-owner comparison now
  compile. Durable x2 `gdn-native` r1 refused its incorrect4MiB catalogue owner
  against the existing exact1MiB contract before numerical cases; parent101,
  empty descendants, evidence saved and owned unit stopped. Caller fixed to1MiB;
  original guard/arithmetic unchanged. R2 matches all19 cases/380 fields/
  64,345,520 words and immutable inputs exactly, per-case physical baseline intact.
  Negative fixture incorrectly confused completed-write initialization with Ready
  exports; first assertion failed,3 controls/final retirement unrun. Failed101
  scope preserved/closed. Correct diagnostic checks actual status-only Ready
  exports and original completion identity; runtime/arithmetic unchanged. R3
  now passes all19/380/64,345,520 words plus4 status-only Ready exclusions and
  actual20-module/native/namespace retirement. Independent all-scope reconciliation,
  parent0/empty descendants saved; owned unit stopped. HIP/Vulkan strict passes.
  Final isolated gate passes2,142 Rust/0fail/87ignored/283 suites and17 Python
  suites/178 cases plus packaging. Initial formatting-only refusal retained;
  module-order correction changes no arithmetic/owner. No model lowering,
  source/profile permit or ordinary/serving grant.

### `55536ce` — multi-row references and connected CPU GDN

- [x] Capture/inspect independent original0.8B/2B call references through514
  populated positions: fresh47/48/49/50 and uniform/ragged512-token chunks,
  two natural decodes, two replays,66 calls/7,608 records/model. All source,
  full last-rowV, layer/state, replay and durable closure scopes inspected;
  owned unit stopped. Schedules/IDs are test data, never runtime routing.
  Same-plan replay is exact; original cross-chunk equality is false.
- [x] Implement source padded64 CPU GDN: actual triangular reductions,
  initialized-C matrix arithmetic, FP64 cumsum/rare decay and BF16 output.
  All19 independent original operator cases/380 fields/64,345,520 words match
  exactly. Source state remains private; one-row chunk is not cached recurrence.
  Normal exp-profile guard unchanged. Retain all prior failed scopes.
- [x] Final reviewed comparison/CPU/diagnostic strict and isolated gate pass:
  2,142 Rust/0fail/87ignored/283 suites,17 Python suites/178 cases plus packaging.
  Unchanged native arithmetic/ownership reuse accepted evidence; this checkpoint
  adds no multi-row HIP/model/serving eligibility. Full scope/evidence in
  [numerics TODO](../numerics-and-context/TODO.md).

### `85f33c7` — canonical source/native lifetime qualification

- [x] Qualify canonical `CacheStore` snapshot/native lifetime ownership. The new
  source owner retains the actual snapshot and duplicates its pinned descriptors;
  native staging paths refuse, while cold preflight still permits staging.
  Two schema/provenance/path controls and standalone/shared-HIP/shared-Vulkan
  strict checks pass. Durable `source-lifetimes` r1 tests both models: canonical
  pin controls, Session/Snapshot/Pending known/fault readers and abandoned
  original pending completion. All14 scopes inspected; parent exit0/empty
  descendants, completed owned unit stopped. Healthy readers release all
  785/781 modules and source/cache pins; faults retain them with a24GiB physical
  fence. Unknown retains752/747 handles,189 completion owners and one event;
  cached logits stay unobserved and no root publishes. Evidence:
  `ordinary-hip-20261031.Jc5XWh/source-lifetime-all-scopes-r1.log`.
  Six healthy r2 scopes additionally prove physical fence clearance and other-owner
  admission, retaining only the original4GiB context/2GiB host charges plus the
  detached64MiB reference lease. All scopes inspected, parent0/empty descendants;
  completed unit stopped. Final isolated gate:2,136 Rust/0fail/85ignored/283 suites,
  17 Python suites/178 cases; protected roots unchanged. No serving enablement.
- [x] Qualify unknown-completion and final-reader release faults on actual
  small-model execution through original primitives; r1/r2 above, not finite27B
  substitution. Unknown cached logits/root publication remain unavailable.

### `1f29a42` — source-bound small-model HIP

- [x] Assemble real source-state lowering, shared resident weights/workspace,
  source-priced cold admission and existing session publication for0.8B/2B.
  Bounded implementation derives state from typed SSA producers, shares one resident
  matrix/workspace set across actual frontiers, and reuse the original session,
  pool, queue, flights and publication. Finite guards remain separate; explicit
  F32/BF16-widened storage, not a renamed CUDA seal/flag. Core assembly passed
  strict compilation. Standalone actual-source preflight now passes both models:
  64 ordered records,11 refusal/accounting controls and root pools4/6/130.
  This is cold pricing, not C64 inference. HIP all-target and shared Vulkan strict
  checks pass. The first x2 physical attempt prepares785 modules, then refuses
  premature resident binding before original initialization Ready. Move pending
  operand binding after that barrier; do not relax initialization checks. Parent
  exit1/MainPID0/empty cgroup verified; in-process native retirement and model
  parity are not established. Failed log:`source-model-physical-r1-08.log`.
  Post-Ready r2 reaches0.8B full-model comparison but fails303 words; first
  after.recurrent/layer0 word50816 is negative zero versus original positive zero.
  All785 modules retire and namespace/source close; parent exit1/empty cgroup
  verified, completed unit stopped. Original initial recurrence adds its decayed
  empty state; CPU/HIP had omitted that addition. Restore actual arithmetic,
  not output canonicalization/tolerance. Four focused host tests and standalone
  strict check pass; initial test's unsupported one-head fixture refusal retained
  and corrected to genuine16-head geometry. Richer per-field mismatch reporting
  stays in test support. Fresh r3 passes both models as detailed below. Review
  also requires every position's capacity to equal the complete record count,
  independently of whether the source has KV domains; both fresh actual-source
  cold controls pass. Source/session remains position-bound/single-row through64.
  Final isolated gate:2,136 Rust/0fail/85ignored/283 suites;17 Python suites/178
  cases, release/installer/shell/Nix. CPU/diagnostic/HIP/shared-Vulkan strict checks
  pass; narrower historical Vulkan lint refusal remains a separate failed scope.
- [x] Capture independent small-model whole-source references from the approved
  cached Torch2.13/Transformers5.17 original runtime, AVX2 CPU, raw published
  parameters and original full forward. Each model:64 genuinely populated
  single-token positions, two independent exact replays,128 calls/15,776 records;
  fullV, layer outputs, rotary positions and every populated Conv4/recurrent/KV
  state. Inspect every record/digest, natural selection, source role and closure.
  `.8B`:1,396,408,320 float words/5,189,864,448B;
  `2B`:1,399,816,192 float words/5,196,680,192B. Original source members remain
  11/12 with authentic indexes,488/632 tensors. Durable local owner exits0 with
  no descendants; both containers/groups/reaps/EOF close. Completed unit stopped.
  These are original-reference results, not HIP parity or serving acceptance.
  Evidence:`ordinary-hip-20261031.Jc5XWh/small-original-r1-{08,2b}` and
  `small-source-reference-r1-validation.log`. No source/image substitution.
- [x] Transfer29 source/reference members,16,744,116,588B, to bounded x2 staging
  with complete size/hash/EOF checks. Import0.8B through canonical `CacheStore`:
  snapshot`d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c`.
  Legacy provenance remains Unspecified, not upgraded. No download or inference
  claim. `2B` now imports12 exact members into canonical snapshot
  `88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52`; no download.
- [x] Physical r3:0.8B/2B full24/full248,320V/all populated Conv4/recurrent/KV
  state,64 positions × two independent natural replays. All15,776 records/model
  inspected;1,396,408,320/1,399,816,192 words exact. Pre/late cancellation,
  proposal discard, session/snapshot pressure, live-owner shutdown refusal,
  independent complete roots, restore/reset and context64 refusal pass. Actual
  native785/781 modules retire, namespaces/source owners close; host unfenced.
  Durable parent exits0/MainPID0/empty descendants; completed owned unit stopped.
  Evidence:`source-model-all-scopes-r3.log`, physical logs and original pinned
  references. Earlier r1/r2 failures remain separate. Assembled gate passes above;
  no production/serving/performance permit or concurrent-root throughput claim.


### `f6fa4b9` — shared source execution foundation

- [x] Share source traversal and optional observations independently of CPU
  execution/layer9 diagnostics. `record_source_token(position,capacity)` derives
  actual full4 Conv, recurrent and KV domains/extents from authenticated geometry,
  retaining original metadata/source ownership. Bound64 tokens/layers; the finite
  wrapper still requires2 positions/64 layers/112 domains. Host194/0fail/1ignored;
  source-only CPU-free and shared-HIP all-target strict checks pass.
- [x] Separate shared HIP kernel preparation from explicit diagnostic probes.
  Preserve existing Qwen/Gemma probe order, issuer/metadata checks, original
  service/queue/flight/native owners and unchanged cold ceilings.
- [x] Share actual GPU attention execution, geometry-sized scratch, source-service
  range/alias checks and matching kernel constructors. Extract sigmoid and KV
  append/output gate; keep the finite attention adapter's position<=1 guard.
- [x] Independent original Torch2.13/cf30153/HF5.17 AVX2 reference covers40 calls:
  8Q/2KV at16 active lengths through64;24Q/4KV at1/2/47/64, random and arithmetic
  cancellation. CPU and real gfx1151 each match all1,774,240 words across360
  fields. Original reference and durable HIP worker both exit0 with verified
  owner/descendant closure. Every17-launch case inspected,150 native modules
  retire, original model namespace closes, completed supervisor unit stops.
  No trained-model, root publication, fault-cancellation or serving claim.
- [x] Final isolated `scripts/check.sh`:2,135 Rust executions/0fail/85ignored,
  283 suites;17 Python suites/178 reported cases, release/installer/shell/Nix.
  Existing non-strict feature warnings match the preceding accepted gate;
  selected CPU/HIP strict checks are warning-free. Initial format, CPU-free
  observer, diagnostic callback/namespace and remote-image failures retained.
  Evidence: external `ordinary-hip-20261031.Jc5XWh`; no repeated finite27B run.



### `d4d5df4` — original eager CPU attention

- [x] Fix PV four-part BMM reduction; retain the distinct projection/QK schedule.
  Original32-case/65,536-word and complete40-case/1,774,240-word comparisons
  are exact;16 analytic arithmetic-cancellation cases cover lengths through64.
  Original seven-token failure retained; no tolerance or source change.

### 6d85559 — common comparison tools, 26 Oct

- [x] Shared model-output schema/checks and exact/default comparison policies,
  independent distribution/operator measurements, strict negative controls;
  complete isolated source gate0/EOF. Both .8B/2B retained C16 output comparisons
  pass; this adds no fresh execution, full-model or cross-backend permit.
  [Policy](../numerics-and-context/CORRECTNESS_POLICY.md) and
  evidence.

### `29a98c1` — HIP source-page events and witness (25Oct assembly)

25Oct integration: accepted H14 pending-event source plus final sticky witness
error projection is now copied into MAIN with fresh mtimes. ROOT independently
matched all14 files/524,658B and modes; README/index preserved. New diagnostic
bound2,640,926B consumes the existing128MiB fixture allowance; conditional cold
host33,530,474,220B is unchanged. Enabled-HIP typing and actual H6/G8/V10 physical
cases remain pending. V's fixed SSH adapter is source-reviewed only. CPU queue
16/32/64, cap/cancellation/HOST and actual P16 tokenizer checks pass separately;
they do not qualify GPU models or performance. The collected CUDA direct-route
ownership/host-cost repair landed in `52f76a0`/`efd7a34`; the final full CPU
gate passed rc0 25Oct and the five-lane batch landed as signed commits
(`8f01635`..`68e13a8`). Five-tree retirement remains pending.

- H14 accepted source is the transferred state behind this commit;
  enabled-HIP typing and the actual H6/G8/V10 physical cases remain open in
  Uncommitted scopes. Vulkan lane source landed in `19ff059` (final five-fix
  strict-SSH adapter source-reviewed; V10 physical pending); Qwen27B audit
  corrections folded into `e8db111`; Gemma4 examples/tools into `332038e`;
  queue serving into `5d40cf5`/`52f76a0`.


### `225fc5e1a520` — shared family sources and finite learned-model diagnostics

Related source commits: `bebfeaf2d817` (gemma4-text-reference), `9af407bf3ff5` (qwen35-27b-window-replays), `2058dcb1ea3f` (facade-qwen27b-hip-source), `71f496b190dc` (facade-gemma4-hip-drivers), `752642361cb4` (facade-shared-hip-lifecycle).
Aggregate source21 qualification applies to the assembled tree; no per-commit
build or general model/backend grant. Historical failures keep their source scope.

#### Current shared source20 hardware checkpoint — 24 Oct

- [x] ROOT accepts the actual x2 offline build/binary binding and complete
  finite known3Q/4G reload plus two unknown1Q/1G lifecycle cases. Revalidated
  original typed receipts, exact1650 source,70dataFD, artifact51808f9e…,
  global fence, both process-group/reap/EOF layers; all earlier failures kept.
  Actual scope.

- [x] ROOT authenticates original Qwen teacher receipt/manifest and independently
  scans allfour248320V BF16 records. Both original call0 select220, while held
  call1 consumes353; compositional natural continuation refuses correctly.
  Fresh natural reference producer/validator/controller preparation required,
  never relabel teacher call1. ROOT+Astra reject correction draft: signedzero
  stillwrong, fresh package table stale, scopes/staging incomplete; replacement
  controller has invented caps/reap-before-signals. No merge/physical grant.
  Coherent corrective design.

#### Qwen27B and Gemma4 optimization audit — 24 Oct

- [x] Separate parallel read-only audit of actual vLLM0.31 benchmark sources,
  stable0.32 and frozen current upstream;20Qwen/20Gemma/15shared comparisons.
  Report, exact model matrix and source links.
  Neither family currently has all applicable vLLM optimizations. Source dispatch,
  planning inventory and source113 assembly do not grant physical/serving/perf.

- [x] Independent full Gemma4 series review: G01–G20 × E2B/E4B/Unified12B/
  26B-A4B/31B, plus shared S01–S15 eligibility. Existing raw K=V projection
  reuse is already in the family schedule; final normalized/rotated KV stays
  distinct. Pinned optimized Triton MoE routing and Torch fallback have different
  reduction schedules. Current E2B GPU12,288-column limit does not admit12B/
  31B down projections; extend source-bound profiles/inventory, not inherited
  limits or permits. Variant KV owner/PLE costs and MAIN versus frozen118
  boundaries are explicit. No new runtime/performance qualification.
  Complete matrix, corrections and reuse map.

- [x] Source466 x2 readiness/control unit reviewed and executed through actual
  packs/builds/GPU-free imports; Gemma Resident20 healthy+fresh unknown PASS.
  Old namespaces/controls immutable; source466 excludes later RMS3/source6.
  Commands, costs and limitations.

- [x] Fresh Gemma source466 source-only pack reviewed:32,286,720B archive
  `28fcd32410715277668534efc14ce18aadf998b0fd5bbde6e759480ad482226d`,
  sourceclosure`b404cb9a831b896d5a179a07a08b27f9fe0ccf3ce9f8e2d5ec2f7839f5d19330`.
  All1576regular tar members' bytes/SHA, selected466 source/modes,11controls and
  13protected guards exact; source/tar owners closed. Local prep grants no fit.

- [x] Gemma fresh source upload/bootstrap/build and complete original P2/source
  closure PASS; actual binary/source identities retained below and in run results.

- [x] Qwen genuine local data/source preparation closed:35member data archive
  56,521,973,760B`8109be7cd03b1232569f312fac75496ee6dfa6da6ccffad13e30d8ec63b09036`,
  source32,276,480B`39ae07bde9a08afc0e8203b09762c4682e93aae934841620e2802dbb4ffdc2c8`.
  Original held source reads/copy hashes stable; all1575source tar members exact,
  selected466modes/10controls/13protected guards exact; shared1562source records
  match Gemma. No downloaded weights or data-derived expected outputs.

- [x] Both original fresh admin/bootstrap/build units CLOSED0; preparation/build
  alone do not establish GPU fit. Actual model scopes remain separate below.

- [x] Both source466 fresh x2 builds passed with actual held artifacts/source and
  complete original owner/EOF closure. Gemma readonly35FD authentication and
  genuine GPU-free new96GiB CacheStore import passed:8payloads10,278,848,001B,
  snapshot`ba32b7693d0f7dcbdf4f00f94d13bd61c838e2d7a927f1879817cd5e74fca8b1`.
  Installed user/PID/net/bwrap readonly35data+binaryFD namespace executed; old
  source/cache unchanged. Subsequent actual GPU dev-bind/Resident20 scope passed
  below; no whole-family or serving/performance grant.

- [x] Gemma E2B frozen466 actual x2 HIP Resident20 healthy+fresh unknown CLOSED0.
  All55diagnostic calls/all35blocks/full262144V/all15KV exact,52commits150rows;
  50normal observer=None calls/50commits145rows preserve actual state/private
  feedback with zero optional producer/KV D2H and repeated selected-weight H2D.
  PLE selected-row H2D remains2,598,400B; explicit state snapshots separate.
  Healthy model/source/native close retains honest4GiBdevice/2GiBhost context
  until process retirement. Freshunknown1producer/0roots/full20GiB fenced/source
  close refused and original owners retained until process retirement. Actual
  184native modules independently priced; complete device17,469,201,928B under
  unchanged20GiB profile.16physical round cases pass; all source/data/binary/
  original groups/one-reap/fullEOF closures pass. Shared sampledVRAM is not an
  isolated peak; seven fresh ELF hashes differ explicitly. No serving/speed or
  current late-RMS/source8 grant.
  Complete actual scope.

- [x] Qwen466 actual original receive+GPU-free new96GiB CacheStore import CLOSED0:
  31payloads55,586,113,293B, snapshot`98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e`.
  Same held binary1fec59d5/sourcea9d86cb4; all35dataFD/fullSHA/source and original
  local/remote owner/EOF closures stable. No model/GPU call from import.

- [x] Qwen466 original x2 healthy sixfull64/all112/two teacher-session matrix,
  then dependent freshunknown authorized. Healthy localSSH18683 CLOSED1 after
  wireless route loss; original local group/reap/EOF closed but remote GPU is NOT
  retired by that receipt. Subsequent configured strict-hostkey Tailscale read-only
  collection confirms original remote healthy PASS/1097.656s: sixfull64calls,
  fourcomparisons/commits/two independent teacher sessions,240,896,000floatwords/
  12positions/zero mismatches, fullV/all112domains128planes/Conv4/priors/finals.
  Ready discard/latecancel/pressure/restore/reset/lastoutput/sourceclose pass;
  117actual native modules/16physical round cases pass. Remote original supervisor/
  child absent, group/one-reap/fullEOF/source/data closure healthy. Local original
  transport failure stays FAILED_CLOSED255, not an end-to-end collector pass.
  Freshunknown88524 CLOSED0 through reviewed LOCAL-only configured Tailscale
  transport derivative:1actual producer/0roots/full16GiB fenced/sourceclose
  refused, original source/native/armedflight retained until process retirement.
  Both original local+remote owner/source/group/one-reap/fullEOF closures pass.
  No healthy replay/recovery. Mandatory native-gpu user/net and held
  binaryFD; supervisor-held35dataFD SHA/lifetime. Gemma's nested readonly-host/PID/
  dev-bind/dataFD namespace is not present in this original Qwen GPU controller;
  import's private GPU-free bwrap is separate. P1 final-owner Pending/Snapshot
  actual HIP fault coverage remains open regardless of finite matrix outcome.
  Complete physical scopes and transport distinction.

- [x] Frozen469 alias-v2 actual P1 final Pending/Snapshot reader retirement:
  all4 fresh HIP cases PASS; ROOT independently checked every actual report and
  original local/remote group/reap/fullEOF/source/binary/35FD/cache-parent closure.
  Internal aliases3/3/2/2, commits0/0/1/1, Candidate1/model1/workspace-target0;
  exactly one true original lease release precedes one native retirement.
  Known:117native modules retire/model0/sourcecloseOK/context4GiBdevice+2GiBhost.
  Fault:117modules/1602handles/service/source retained/full16GiBfenced and
  sourceclose refused until actual process retirement. Each real64layers/
  128proposedplanes/full248320V; unchanged numerical matrix reused, no replay/
  old-order negative/natural-temporal/serving/speed grant. Original failed469
  incomplete internal alias census remains failed; exact equality preserved in
  repair. Genuine own P1 cache reused with actual locks, no second55GB import.
  Four-case results.

#### Current model/backend checkpoint — 23 Oct

- [x] **Original27B final63 tail, external boundary only:** pinned public CPU
  reference and the existing Rust `OriginalWindowOperators::execute_output_tail`
  agree exactly on all2,609,152 BF16 words: four external post-attention probes,
  independent1+3 rows, two repeats, nine complete streams including248320 head.
  Actual31-file/18-shard full source identities, held reference FDs, pre-cancel,
  real exhausted-host refusal, output retained after caller drops and final
  host0/unfenced pass. Nine Python fixtures, Rust example3/strict Clippy and
  complete isolated scripts/check.sh pass. Expected pin is sealed after actual
  independent validation; no expected bytes supply computed stages. Scope ends
  at this tail: full64-layer producer,112-domain StateRoot, GPU/serving and
  performance remain open. Source now integrated in MAIN and ROOT; fresh MAIN
  full checkgate passes. The external-tail numerical proof remains the original
  ROOT replay above; no fresh full27B execution follows from source convergence.

#### Parallel model work — contained integration, 22 Oct

- [x] Completed combined40-path CPU donor integrated into ROOT ISO with fresh
  bytes: Qwen27B final63 attention→existing output tail plus Gemma4 genuine
  26B-A4B MoE through the same mathematical backend/source-window/session paths.
  Reciprocal source review, combined CPU libraries/replays and strict all-target
  Clippy pass in isolation. Learned Qwen rotary/BMM parity remains unqualified
  (reference pinNone); Gemma learned checkpoint/oracle not yet qualified.
  Source readiness does not establish trained/native/serving/performance support.
  This and the follow-on CPU batch now converge into MAIN; final assembled
  isolated MAIN gate PASS1531 Rust/0failed/81ignored/260suites plus18 namespace
  fixtures and complete scripted release/installer/lint/qualification checks.

- [x] Follow-on CPU model source batch integrated into ROOT ISO: Gemma31B
  exact60-layer/60-owner analytic schedule and21504-column windows (113isolated
  CPU tests/strictClippy PASS); Qwen27B original64-layer traversal/shared H48
  GDN hook/private SessionAuthority diagnostic (176/82/74libraries+6replays,
  strictClippy PASS). Existing public trained/native routes remain refused.
  Qwen initial-one is not originalchunk64; minimal Conv history3 is distinct
  from original HF4. Real retired H48 exp differs2/48 and recurrent state
  5539/786432 words; generic f64 exp also fails. Preserve fatal exact comparison,
  no tolerance/correction or complete112-domain/full64 numerical claim.

- [x] Complete owner-authorized managed HF Gemma4 E2B pull at pinned
  3e22461f65e89153144f8adb70e3b8c2cc9845a7. Tokenizer/config sidecars are
  acquired and verified. Owner-approved canonical cache64→96GiB applied,
  preserving models; full8file/10,278,848,001B managed checkpoint closure
  published and acquisition hashes verified. Offline full closure verified;
  authentic263,952B header/2,011BF16 tensors and derived index prepared, all600
  text members match registered geometry. Acquisition grants no Rust/native or
  serving qualification; original learned reference/replay results follow below.

- [x] Gemma E2B original learned CPU reference executed and independently
  validated: full checkpoint, BF16/eager, prompt4 then two natural continuations,
  two independent cache cohorts,93 records/full262144 logits/all15KV owners and
  exact consumed priors. Original8-file source and owned lifetime close healthy
  under12GiB/4CPU. Strict Rust AnalyticF32TextV1 replay completes the full35-block
  first call, rejects logits[0] (`c1ce0000` vs `c1ce9ba0`), publishes no root,
  retains unchanged source and releases reservations to0. Neither numerical
  parity nor native/serving/performance support follows from this failure.

- [x] Gemma BF16 whole35-block candidate and producer-boundary tracing merged
  into ROOT ISO (20 paths); default analytic arithmetic and trained refusals
  preserved. Source-defined embedding/PLE scales, direct-gamma RMS, rotary,
  projection/BMM, residual and final casts use the same ReferenceText engine.
  CPU tests/strict Clippy pass. Fresh original reference2 passes all natural
  calls, fullV/all15KV/repeats/priors/source/lifetime,1981 producer records.
  Strict whole35 replay rejects first original-order boundary at layer0,
  position0,ffn.gelu[416]: source -0 (80000000), candidate b4240000.
  Root/frontier remain0, final reservations0; this is not learned parity.

- [x] Resolve Gemma candidate transcendental arithmetic at its source:
  faithful pinned BF16 AVX2 GELU/tanh schedule, same full-range formula and
  source saturation; no expected operands or input correction table. CPU batch
  passes; strict whole35 replay against unchanged healthy reference2 closes the
  selected producer prefix through810 complete records, then rejects layer12,
  position0,ple.post_norm[880] (3b830000 vs3b820000). Same1981 observations,
  root/frontier0, unchanged source/final0 and original owned closure. Seven
  source paths now converge MAIN/ISO. Pinned ATen pow(-.5) selects1/sqrt;
  candidate general powf differs. Shared source-shaped RMS correction is now
  merged MAIN/ISO; CPU batch/strict Clippy PASS. Actual whole35 replay matches
  all1981 selected initial producer records and initial+first cached fullV/all15
  KV pairs, commits greedy886→2915/frontiers4→5. Second cached call fatally
  differs logit0 (c1b00000 vs c1b10000); prior root2/frontier5 unchanged, source
  and actual owned closure healthy/final0. Its KV comparison was not reached.
  Detailed cached producers were not captured, so initial matches do not
  establish cached arithmetic. Extend all-call diagnostic comparison/tracing
  within existing caps, then compare a fresh independent producer reference.
  This was the intermediate diagnostic limit; later PV closure below supersedes
  its selected three-call failure. General trained/native/serving stays refused.

- [x] Qwen27B original full64 producer executed healthy: teachers11→353 with
  two independent cache cohorts, all851 raw source roles/67modules,1040 records/
  934,776,928B, authentic Conv4/FP32 recurrent/head-majorKV. All851 observed source roles
  are BF16, no source casts. All31 whole source
  identities/mapped bytes unchanged, owned exit0/group/container/EOF close.
  Eleven additive producer tools plus contained observed-exp causal test merged
  into ROOT ISO; source-free Python protocol8+4 fixtures PASS. Independent fresh
  original archive/source validation PASS all1040 records/exact repeats/priors/
  fullV/all112 domains and source/lifetime. Rust parity remains false.

- [x] Qwen original full64 archive connected to the existing Rust diagnostic,
  explicit HF Conv4→minimal3 mapping and complete available-record comparison.
  INITIAL1 earliest producer divergence and correction remain tracked below.

- [x] Separate cached Qwen GDN exponential correction, finite original profile:
  actual original SSE HA dispatch reconstructed with mathematically derived
  split128table/separateF32 operations; both A_log→A and logdecay→decay computed.
  Authenticated H48 connected producer/all786432state words bitexact; legacy
  2/48decay and5539state negative control preserved. Actual full64 replay3 closes
  initial+cached/2independent sessions/all1040records/240896000words including
  all4Conv/completeKV/fullV, source/ownership healthy. No golden operands or
  looser limit. Numerical primitive's explicit finite normal domain remains;
  general mode/tails/natural/long/native/serving/performance stay unqualified.

- [x] Qwen full64 Rust replay/source-owned scratch unit merged into ROOT ISO
  (13 paths): same traversal/SessionAuthority, explicit Conv4→minimal3 and
  head-major→token-major mappings, expected-only completed-boundary observer.
  H48 transient scratch retires after synchronous compute; output/state retains
  original ownership. Whole-replay host envelope768MiB, derived upper651296768B;
  old128MiB leaf limits unchanged. CPU105 checks/strict Clippy pass. ROOT sealed
  only the expected-target reference pin after validating actual retired raw
  archive/manifest/invocation/source. No kernel operand or runtime permission.

- [x] Recover the first learned Rust replay's pre-boundary GDN output capacity
  refusal with bounded exact output allocation below; no raised caps. Initial
  refusal opened no expected archive and kept root/final0/source/owned closure
  healthy. Subsequent full64 replays now reach complete numerical comparison;
  startup-only namespace/affinity refusals establish no numerical result.

- [x] Qwen bounded GDN output correction integrated MAIN/ISO: declare/reserve
  exact output before fallible collection, retain capacity and element bounds,
  reject short/excess/original errors. Covers activated/gated and analogous
  cached recurrent BF16 output, unchanged arithmetic/caps. H48 reproducer
  confirms prior capacity8192/len6144; related CPU47+whole-window5 and strict
  Clippy pass. Corrected learned replay5 completes the actual64-layer proposal,
  then strictly rejects layer9 output word13 (3cc80000 vs3cc60000). Embedding,
  layers0..8 and first13 words of layer9 match,51213 words in this reader order;
  no post-state/internal-stage comparison was reached, no cached call ran.
  Source before/after/full expected SHA/EOF, pre-cancel/real pressure and actual
  owned closure pass; root unchanged/commits0/final host0/unfenced. Observed
  boundary reservation517760000B is not an exact peak. No causal attribution
  to older cached exp results. Next same completed callback must compare all
  available state/boundary/fullV records before refusing, with bounded summaries.

- [x] Complete Qwen proposal comparison source merged MAIN/ISO;9 fixtures and
  strict Clippy PASS. Actual learned6 compares all196 initial records/39842304
  float words plus3 position metadata words. All20 Conv3/H/KV tensors through
  layer9 exact; first differing state is layer10 Conv after known layer9 output
  divergence. First bad layer9 output differs381/5120 words. FullV differs
  197638/248320; no commit/root unchanged/final host0/unfenced and full source/
  expected/owned closure pass. No hidden earlier state mismatch was found.

- [x] Qwen layer9 causal diagnostic source merged MAIN/ISO (20 paths): opt-in
  fifteen borrowed producers from the same full64 Rust traversal, completed
  full-proposal and48-record prefix comparison before numerical refusal. No
  arithmetic/default/native change; conservative upper664928256B under same
  768MiB cap. Python6/session6/example10/strict Clippy PASS. Original full64 pin
  unchanged; separate prefix pinNone until independent actual validation.

- [x] Original64-object prefix independently validated: two fresh initial
  caches/135 used roles/18 logical domains/96records/52355504B, all66 overlaps
  byte-exact to unchanged accepted full64 original. Stop after layer9 source
  unload; source whole checks/31FDs/actual process+container+group/reap/EOF close.
  ROOT checked artifacts and sealed distinct expected-only prefix receipt
  14593B SHA4caffb384f0a67b20bb3a81aded8fc151b4bfd949659aab28cb2d5bf7a02b657.
  Old full64 pin unchanged; no original final/head/full-model claim.

- [x] Actual full64 layer9 causal replay closes with strict numerical refusal:
  input/InputNorm/QKV/Z/B/A exact; first error GDN core2/6144 BF16 words,
  word806 actualb6d60000 vsoriginalb6d70000. NormGate exact, gated2→Out32→
  postresidual3/postnorm3→MLP divergences→381/5120 output differences. All20
  layer0..9 state tensors exact; first state error layer10Conv downstream.
  Full196-record comparison reproduces learned6. Root unchanged/commits0,
  source/31FDs/expected/actual owned closure healthy, finalhost0/unfenced.
  Observed boundary530355200B<derived664928256B<768MiB is not a peak.

- [x] Correct Qwen INITIAL1 GDN core at its source. Genuine original pads to64
  BEFORE intra-chunk F32 matmul; current product+sum_inner128 is not a proven
  equivalent reduction. Actual MKL SGEMM_BATCH(T,N)/four-thread dispatch and
  learned inner producers identify sequential FP32 FMA as the correction.
  Shared primitive and same-iterator diagnostics integrated; complete initial
  full64 replay passes below. Cached MKL exponential remains separate/open.

- [x] Qwen actual inner-prefix causal comparison closes: convolution/activation/
  Q/K/normalizedQ/K/scaledQ/betaV all exact; first mismatch QK36/48 F32 values,
  then4549/6144 rawcore and2 BF16core words. FMA candidate using only genuinely
  computed Rust scaledQ/K/betaV matches all48 QK and6144 rawcore words exactly.
  Original116-record capture joins all96 oldprefix+66full records; ROOT reviewed
  expected-only SHA9355c45eef22726c25710faaaf897777fa6f9ab47f7dec9780262289a7873c48
  and12 actual marked MKL dispatch intervals. Actual unpublishedprefix callback1/
  commits0/rootunchanged, source31FD/ownedclosure/final0/unfenced. Report
  SHA51b5d18f6209b2f2472e034814a593cbbce8baf522e2ec79e9e1e3c0b454851f.
  Shared INITIAL1 sequential-FMA primitive now wired and30 reviewed source
  paths merged MAIN/ISO. Actual full64 replay: two independent INITIAL1
  teacher11 proposals,196 records/39,842,304float words each; all79,684,608
  words exact including fullV and mapped state. Two callbacks/commits, actual
  pre-cancel/pressure/retained-output/source31FD/owned closure/finalhost0 pass.
  Replay204551B SHA34c81e5118c8df4ad275ff0833e372cbf70eca54def149f76c14476626e1465b.
  Complete Conv4 equivalence, cached353/MKLexp, natural/native/serving/performance
  remain unqualified. MAIN gate5 PASS1645Rust/0failed/86ignored/265suites;
  later common cache/backend drafts are outside this gate.

- [x] Gemma all-call diagnostics integrated MAIN/ISO (10 paths):3965 producers/
  22598144B within unchanged caps, complete numeric scans before refusal. Fresh
  original v2 capture/independent validators PASS; ordinary fullV/KV raw and all
  1981 initial producer records equal immutable reference2. Gemma19/example5/
  Python11/strict Clippy PASS. Actual Rust calls0/1 match all1981+992 producers,
  fullV/all15KV; call2 compares all992 producers/all31 fullV+KV records. Earliest
  actual mismatch is layer9/position5 attention.pv[2421] (head4/channel373), one
  4096-element PV word:3d460000 vs3d470000, with exact observed six-term inputs.
  Callback rejects despite matching greedy886; root2/frontier5 unchanged,
  source/owned closure healthy/final0. No full three-call parity promotion.

- [x] Gemma source-shaped BF16 PV correction merged MAIN/ISO (5 paths): pinned
  GEMM-NN four FP32 partials/tail/final order, source small-BMM branch and full
  masked-prefill contraction from actual RootAttempt call geometry. Default
  analytic/QK/GEMV, source identity, caps and native eligibility unchanged.
  PV4/reference11/Gemma19/example5/strict Clippy PASS. One learned whole35 replay
  against unchanged healthy v2 matches all3965 selected producers and all93
  fullV/KV records across three natural calls886→2915→886; roots1/2/3,
  frontiers4/5/6, source unchanged/final_reserved0 and actual owned closure.
  Report SHA199ca15df9d6d02017b2fb3fff94bcaeb1bd4dbc6a669bd4f5850486bc3fee6f.
  Scope: authentic4-token prompt plus two natural cached calls only; general
  trained/native/serving/performance support remains unqualified.

- [x] Gemma selected learned lifecycle source5 paths merged MAIN/ISO; existing
  completion callback handles late refusal/cancel with no new engine hook.
  Two actual sessions, pre-cancel/layer9 observer refusal/completed refusal/
  post-comparison cancel/same-root retry/natural survivor; full producer/fullV/
  all15KV comparison and actual root/KV/reservation invariants. Gemma20/example6/
  strict Clippy/release PASS. Same128MiB+8MiB limits; one actual learned run active.

- [x] Actual Gemma learned lifecyclePASS: two natural sessions886→2915→886,
  roots1/2/3/frontiers4/5/6. Pre-cancel/actuallayer9PV refusal have0completed
  callbacks; completed refusal+latecancel each compare992producers/fullV/all15
  KV then preserve root1/allKV hashes/reserved79441036B. Retry+survivor pass;
  all8callbacks/9914producers/248completed records exact. Source/actual owned
  closure/finalreserved0 healthy; selectedCPU only, generalflagsfalse.

- [x] Assembled108-path MAIN isolated fullcheckgate4PASS:1560Rust/0failed/
  82ignored/261suites,18Python namespace checks, complete scriptClippy/release/
  installer/lint/qualification/shell/Nix. Model learned runs above are separate
  real-source checks; neither test durations nor Qwen refusal grant support.

- [x] Gemma bounded tokenizer/text preparation source merged MAIN/ISO:
  approved32,169,626B tokenizer uses BPE262144 vocab/514906 merge pairs,
  bytefallback/fuse_unk, Replace spaces→▁/Split and identity single-sequence
  postprocessor; no implicit BOS. Reuse tokenizers0.22.2 algorithms via bounded
  typed streaming construction; full generic JSON graph is not a fit proof.
  Actual original/Rust comparison passes46 text and15 byte/control decode
  cases in both special-token modes. Requested GlobalAlloc construction peak
  94099192B/retained57113812B, notRSS; original source/owner closure and final0
  pass. Construction116MiB+8MiB control plus4MiB caller fits128MiB admission.
  Source review fixes serialize allocating operations nonblockingly, retire
  provenance before admission and verify final source stamps after hashing.
  Tokenize→drop leaves only64KiB IDs/provenance before model load. Focused
  Gemma24/featureexample7/legacyexample6/strictClippy/Python6 PASS. Opt-in
  --plain-text wiring uses actual tokenizer IDs and the same learned35-block
  engine. One actual replay PASS: all3965 producers and93 fullV/KV records exact,
  natural886→2915→886, roots1/2/3/frontiers4/5/6, unchanged source/final0 and
  heldbinary/process/group/reap/EOF closure. Report SHA
  716ee16ec29e1b80855055c873254f2421e57029a1766bb9bbf4abd569998354.
  Final assembled gate pending; default CPU gate now includes optionaltokenizer
  feature and six source-only Python contract tests.
  No chat/multimodal/generaltrained/native/serving/performance promotion.

- [x] Gemma ordinary plainCPU31-path candidate integrated MAIN/ISO: managed
  held SnapshotLease/source windows, bounded selected-ID decoder reusing source
  decoder algorithms without retained BPE graph, private same-session greedy
  feedback/EOS[1,106,50], explicit CLI profile. Derive whole128MiB coexistence;
  whole derived108773100B fits128MiB; bounded decoder61 actual cases in both
  special-token modes exact, original source/final0/owned closure healthy.
  Full assembled gate6b PASS1713Rust/0failed/88ignored/266suites plus scripted
  checks, including candidate CLI feature. This is source/decoder acceptance;
  broader ordinary runtime qualification remains open below.

- [x] Complete frozen actual seven-cell Gemma ordinary matrix: genuine plain
  M1/2/3/4/32/57 plus UnicodeM3, natural extent64/fullV/all15KV/consumedpriors,
  source/cancel/refusal/retry/sibling checks. Original captures and lossless
  BF16 archives within unchanged caps. Actual Rust PASS50natural committed
  calls +2completed rejected proposals,52 fullV/all15KV comparisons and10710
  actual35-block row-boundary events,0mismatchedwords. Pre-cancel/refusal/late-
  cancel/retry/independent survivor/pressure pass. Sourceafter true, prepared
  3670016B→caller3145728B→final0. Report255906B SHA
  cef7dd0dddc18710caff6e6a23c6b8046c401507e635b8acd68a8745b62ace1e;
  ROOT independently checked numerical counts/frontier64/report/source/owned
  closure. Frozen binary unchanged/FDclosed, groupabsent/reaped/EOF/cleanup[];
  same original7200s deadline including bounded855.9s pause, no recapture or
  expected operands. Finite ordinary CPU candidate scope only; generic trained,
  chat/native/HTTP/performance flags remain false.

- [x] CLI dispatch successor integrated MAIN/ISO: option-position scan preserves
  existing Qwen --prompt '--source-profile' and every existing value flag/alias,
  while selecting the explicit Gemma profile. Eight matching-feature CLI tests
  and strict Clippy PASS; both original parsers and frozen matrix unchanged.
  Assembled isolated gate7 PASS1715Rust/0failed/88ignored/266suites plus scripted
  checks; actual Gemma matrix retains its immutable earlier binary scope.

- [x] Qwen27B CPU source-window output tail integrated into ROOT checkout: final FFN norm → gate/up → staged BF16 SiLU/multiply → down → residual → final norm → full vocabulary, through existing MathematicalBackend/HostMath. Fourteen owned paths merged with fresh mtimes after exact parent checks; integrated model67/core17 tests PASS. Explicit post-attention input remains the boundary; no trained whole27B/112-domain/serving parity claim. Scope and checks.

- [x] Complete isolated CPU integration gate now covers Qwen27B + Gemma: scripts/check.sh PASS,1490 Rust test passes/0failed/80ignored across257 suites,18Python checks, strictClippy/release/installer/shell/Nix PASS,0warnings. Full trained inference/native/serving/performance qualifications remain open.

- [x] Gemma E2B source-bound AnalyticF32TextV1 CPU reference integrated: one generic full35-layer schedule,15KV owners/shared consumers,PLE/proportional rotary/sliding attention/finalnorm/tied full vocabulary and original SessionAuthority transactions. Eighteen owned paths contextually merged with fresh mtimes, preserving27B. Tiny genuine source-window fixtures/nonzero synthetic continuation/rollback and complete CPU integration gate PASS. Scope and checks.

### fff1842 — trained BF16 operator qualification

- [x] **Native CUDA CPU-profile BF16 projection:** both original Qwen3.5
  sources, layer3 q/k/v windows and teachers11/353, B1/independent B1/B2/4/8:
  163840 raw F32 accumulation words match the accepted CPU64 operator and
  163840 rounded BF16 words match authentic public archives exactly.
  Same sealed full-source windows, original CUDA queue/service/leases/Ready;
  pressure, pre-cancel, source/axis refusals, final physical0 and fresh actual
  abandoned-flight source/completion/fence retention pass. Synthetic328
  case/band pairs cover source widths64..8192, signed zero, subnormals, RNE,
  FMA/reduction order and canaries; eight fresh FP32/BF16 overflow flights
  withhold Ready and retain original quarantine. Strict Clippy/five focused
  tests and independent trained/synthetic raw-byte validators pass. This is
  the explicit CPU-target profile, not vLLM CUDA arithmetic, full HF/GDN,
  model StateRoot or a throughput claim. Original failed build/import checks
  and their additive harness corrections remain preserved.
- [x] **Original GDN convolution/SiLU fragment:** both authentic HF sources,
  layer0 teachers11/353, initial padding and cached-tail inputs: all122880
  BF16 words across raw convolution, activated output and canonical next3
  history match independent public Torch operators exactly. Public outputs
  first reproduce original activated/K4 archives. Same ForwardPlan/HostMath,
  sealed raw BF16[C,1,4] SourceParameter and externally authenticated inputs;
  actual pressure/pre-cancel/wrong-role, retained output after callers drop,
  full parameter stage accounting and final physical0 pass. Core10/artifact2/
  model48 tests and strict CPU/CUDA/Vulkan checks pass; trained replay has
  independent all12-file signed-bit validation. Standalone JSON-macro syntax
  failure is preserved; fresh ROOTV7 changes only harness parentheses.
  Full HF/session/checkpoint guards remain closed. Initial FLA chunk64,
  cached recurrent state, coefficients/gated norm and full logits/StateRoot
  remain required before enabling original2B/27B inference.
- [x] **Composed BF16/conv phase:** complete isolated1251 Rust tests,
  zero failures/70 ignored/248 suites,18 Python tests, release/installer/Nix
  checks pass. Composed strict CUDA/qualifier/Vulkan and CPU-free binding8/
  GPU cold-refusal2 tests pass. Both approved original release cache-direct
  and HF-import routes reproduce full248320/all42 for both models and retain
  original source/lease/mutation/reclamation guarantees.

### fe2a342 — original attention and reference operators

- [x] **Original CPU attention fragment:** both authenticated sources at
  layer3, teachers11/353, source-36-F32-restored profile: all47104 raw BF16
  words across seven projection/view/QK-norm outputs match authentic original
  captures, including signed zero. Same HostMath/ForwardPlan and sealed source
  windows; real source-pool pressure, pre/mid-cancel, foreign input/provider,
  retained output after callers drop and final reservations0 pass. Explicit
  external hidden inputs establish no preceding producer or StateRoot.
  Focused16 tests, strict CPU/CUDA/Vulkan, both approved original release
  routes and complete isolated1243-test phase pass. Fresh helper strict build,
  full source scans and owned process/group/EOF cleanup also pass.
  Earlier metadata-list and omitted second4MiB binding-accounting failures
  remain preserved; corrections change only the replay harness. RoPE, KV,
  attention BMM/softmax, GDN/FLA, full-HF logits/StateRoot and27B stay open.

- [x] **Authentic vLLM projection operands:** read-only extraction from the
  accepted four-call eager-B1 capture preserves all original full496640-logit,
  320-source-audit, provider and cleanup guards. Six raw BF16 files,36992 bytes,
  bind actual teacher11/353 inputs/results, public GEMM pointers/settings and
  learned QKVZ(qkv,z)/BA(b,a) row hashes. Ten transport tests and independent
  rederivation pass; result f0981e62. No new model/GPU execution or dtype cast.
  Native BF16 arithmetic, opaque provider allocation admission and full-HF
  execution remain unqualified.

- [x] **Original2B paired attention observation:** fresh plain/observed CPU
  captures preserve all196 raw tensors/four full248320 logits/168 canonical
  domains/60 prior intermediates against the accepted two-profile reference.
  Observed capture adds216 genuine BF16 tensors across six attention layers,
  nine stages and teachers11/353 in both original loader profiles,688128 bytes.
  Exact signed-bit/shape/stride/source checks, unchanged archive validator,
  all632 source/617 loaded parameter audits and owned group/container/EOF
  cleanup pass. Ten parser fixtures pass. Diagnostic elapsed44.56s/42.01s;
  no benchmark or physical RAM admission claim. Result e45e1903 qualifies
  transparent reference-stage availability, not Rust attention output,
  full HF execution/StateRoot, GPU/FLA, long context or trained27B.

- [x] **Genuine pinned vLLM V1 eager B1 public GEMM observation:** four
  unchanged original0.8B layer0 QKVZ/BA projections at teachers11/353 use
  cublasGemmEx, BF16 A/B/C, FP32 compute, requested DEFAULT_TENSOR_OP,
  default math/host pointers/atomics disallowed, alpha1/beta0 and explicit
  8519680-byte workspace. Actual full tensor/workspace allocation extents,
  original provider versions/mapped SHA and loaded320 source roles before/
  after pass; plain/observed all496640 logit words are exact. Strict observer
  build and all three owned process/container/group/EOF cleanups pass.
  Original header-build and generic resolver failures remain preserved;
  additive exact already-loaded provider binding has no alternative lookup
  or math fallback. Prior resolver failure cause remains unproven.
  This records public requests, not hidden selected kernels, all42 state,
  wider/default graphs, Zerogravity GPU math/profile or matched performance.
  Qualifier result55d68c7a; explicit workspace alone does not qualify opaque
  library allocation admission. Pinned default vLLM loader/quant registries
  have no GGUF entry; original BF16 remains the matched-source route.

### bfe62df — leased source-window execution

- [x] **Shared source-window HostMath fragment:** original27B851-role
  namespace and same PlanBuilder/HostMath embedding→ordinary RMS→full-column
  projection now execute genuine trained bytes without source materialization.
  Both tokens11/353 match all40,960 independent BF16-widened reference words,
  including full5120-wide embedding/norm and10240-row QKV. All18 shards/
 55,563,006,776B are verified through retained FDs. All80 authentic128-row
  windows preserve5120 input columns; maximum real QKV staging charge8,388,656B
  and raw norm staging4,194,328B are measured, not inferred from requested bytes.
  Each output retains admitted64KiB Output+960KiB Scratch and source issuer
  through last drop. Real stage-triggered mid-cancel, pre-cancel, pool pressure,
  foreign-source/config/index/token refusal and retained output comparisons pass;
  final reservations0/unfenced. Actual92.74s includes90.79s source scan;
 18,736KiB observed RSS is not physical free-RAM admission evidence.
  Fresh MAIN-linked original0.8B three-operator regression also matches all
 16,384 words/final source0. Focused17 artifact/1CPU/5model, strict CPU/CUDA/
  Vulkan/qualifier Clippy and full isolated1243 Rust/0failed/70ignored/248suites
  plus18Python/release/installer/Nix pass. Both approved original cache-direct
 17.22s/HF-import22.74s release routes pass fullV/all42/reclamation for both
  models. Only four pointless borrowed-value test drops needed repair. This is three pure state-free operators,
  frontier delta0: full112-domain27B logits/StateRoot and streamed inference
  remain unqualified.


### 5350a4d — typed ordinary math and source windows

- [x] **Typed ordinary RMS in the shared schedule:** the same PlanBuilder/
  HostMath embedding→raw InputNorm(0)→GdnQkv(0) fragment preserves source
  parameter identity, BF16 precision, epsilon1e-6 and explicit packing.
  Fresh MAIN replay matches all16384 genuine original0.8B reference words,
  two tokens11/353, with final source reservation0. Unaware providers and
  GPU plans refuse before callbacks/source admission; full HF session,
  forward and checkpoint guards remain closed.
- [x] **Sealed rank1 parameter windows:** BF16/F16/F32 raw ranges retain
  original full descriptors, issuer, opened source and actual staging charge;
  source/cancel/corruption/capacity/drop tests pass. Partial ranges never
  become complete TensorSource views. This is transport, not27B inference.
- [x] **Closed original BF16 row-window projection:** authentic original
  full-matrix descriptors and complete input columns reuse the accepted
  CPU64 dot without changing its arithmetic. Output-row partition, width5120,
  foreign source/range/dtype/nonfinite/cancel/provider and lease tests pass.
  No partial matrix/provider substitution or final BF16 cast; caller must
  admit private output/scratch. Same-HostMath27B integration remains open.
- [x] **Closed pinned F32 softmax:** source Vec8 maximum/sum order, unchanged
  SLEEF exponential and F32 reciprocal/multiply, width1..512. Genuine public
  full3599-case replay matches1838736 output words and3 refusals; authenticated
  default72-case golden preserves11280 expected words/3 refusals. NaN/+Inf/
  all-masked rows refuse. No legacy GGUF or full HF attention enablement.
- [x] **Composed acceptance:** focused core9/artifact16/CPU47/model6 pass,
  compact default5 pass; full isolated gate1241 Rust/0failed/70ignored/248
  suite runs plus18Python/release/installer/Nix passes. Strict composed CUDA+
  HF+CPUcache, Vulkan serving and CUDA qualifier pass; CPU-free HF binding8
  and GPU cold refusal2 pass. Both original cache-direct/HF-import RELEASE
  routes pass(18.88s/24.75s), full248320/all42 and final source reclamation.
  Full27B Rust reference comparison, streamed model state and CUDA/FLA remain
  open. Compilation/type and Clippy-only first failures were fixed; no
  mathematical tolerance or full-profile guard changed.


### c5eb1f8 — closed pinned sigmoid and ordinary RMS

- [x] **Closed pinned BF16 sigmoid:** explicit contiguous iterator spans,
  vector32 prefix plus the original scalar tail, private SLEEF and licensed
  Arm/glibc-FMA arithmetic. Genuine public Torch and Rust replay match all
  326753 output words, including all65280 finite BF16 values in vector/scalar/
  mixed call shapes and both actual original beta16 calls. No host exp,
  fitted output table, numerical-profile enablement or GGUF math change.
- [x] **Closed pinned ordinary RMS:** raw immutable rank1 BF16/F32 learned
  weights, exact BF16 input, source four-Vec8 reduction/carry order at widths
  256/1024/2048/5120, F32 division and runtime(1+raw weight), then final BF16
  cast after the F32 product. Actual original .8B122 norm calls preserve98
  prior full-logit/cache checks;32 public width/dtype fixtures cover the
  larger geometries. Rust matches all154 cases/1694 full stage fields/
  1680488 words exactly. Width fixtures do not qualify2B/27B inference.
- [x] **Composed source-free gate:** complete isolated check1218 Rust passed,
  0failed/69ignored/248 suite runs plus18Python, release/installer/Nix;
  ordinary RMS7 focused tests and strict CPU Clippy pass. Independent source
  review authenticates every6792 compact golden word from genuine public
  archives. Strict final composed CUDA+HF, Vulkan serving and CUDA qualifier
  Clippy pass; both approved cache-direct/HF-import release routes pass
  (20.09s/24.88s), both original models, full248320/all42, independent sessions,
  source leases and reclamation. Original-HF full session/forward/checkpoint
  guards remain closed; coefficient exp, initial chunk64, attention and
  physical model/state integration are still required.

### 2a32aff — typed source composition and vector softplus

- [x] **Typed original-source operator integration:** explicit program
  profile and activation precision, BF16 OutputInput embedding/projection
  contracts and raw SourceParameter metadata use the existing PlanBuilder
  and HostMath. Private operator slices carry no domains, logits receipt
  or frontier advance. Unknown physical providers and resident GPU plans
  refuse before source reads/admission. Raw learned parameters stay borrowed
  from the same owner; existing RootBinding descriptors distinguish initial/
  cached phase, BF16 conv/KV and FP32 recurrent axis layouts. These metadata
  views grant no freshness, state transport or publication capability.
  Complete original-HF session/forward/checkpoint guards remain closed.
- [x] **Genuine typed operator qualification:** pinned public Torch
  F.embedding for original tokens11/353 followed directly by independent
  GdnQkv(0), FfnGate(0) and tied Output projections matches every Rust bit,
  including all248320 words of both output projections. Eight reference
  payloads preserve518144 values; same loaded source, raw matrix pointers,
  two-node recorder, zero initialized state and final source reservation0
  are checked. No input normalization, complete layer/model logits or
  GPU/27B inference is claimed by this pure operator composition.
- [x] **Closed pinned FP32 vector softplus:** source beta1/threshold20,
  finite general-F32 contiguous spans divisible16, explicit SLEEF3.8
  compensated log1p/exp/FMA order and BSL notice. Actual32 original biased
  alphas and28464 adversarial F32 values, reordered values and16/32/48/64
  spans match public Torch bit for bit. No scalar-tail, MKL coefficient
  exp, general profile or default GGUF arithmetic change.
- [x] **Typed/softplus composed gate:** full isolated check1213 Rust
  passed/0failed/69ignored/248 suite runs plus18Python, installer/release/Nix;
  focused core/CPU/model158 passed/2ignored, CPU-free binding10 passed,
  resident cold refusal2 passed. Strict composed CUDA+HF, CPU-free HF,
  Vulkan serving and CUDA qualification Clippy pass. Both approved original
  cache-direct/HF-import release routes pass (17.15s/23.12s), both original
  models, full248320/all42, independent sessions/source lifetime/reclaim.

### cadcbd9 — closed pinned original-HF CPU operators

- [x] **Closed pinned CPU original-HF operators:** source-bound BF16
  four-tap convolution, FP32 width128 cached GDN, raw-F32-gamma gated RMS
  prefix and contiguous vector SiLU. No model/session/initial-chunk permit;
  default GGUF/scalar profiles stay unchanged. Convolution preserves four
  independent FMA partials followed by direct adds and BF16 output. Cached
  GDN uses direct query division by sqrt128, actual key-major FP32 state,
  materialized key reductions and separate update multiply/add; observed
  decay is an explicit input. RMS casts normalized core before raw original
  F32 gamma, retaining the FP32 product. SiLU ports pinned SLEEF3.8 AVX2
  exp/FMA/scaling and FP32 division with source attribution/license, only
  finite exactly BF16-widened contiguous inputs with length divisible16.
  Twenty-eight focused Rust tests pass including old projection/reducers.
- [x] **Actual closed-operator Rust qualification:** untouched pinned
  Torch2.13 public SiLU with observed SLEEF AVX2 provider supplies exact
  outputs for ALL65280 finite BF16 inputs plus4096 actual source gates;
  Rust matches every F32 bit. Full16-head cached replay matches262144
  state words plus5*2048 normalized/scaled/core/output words. Gated RMS
  prefix matches8256 words across both actual tokens/all16heads.
  Convolution and composed vector-SiLU/BF16 match all6144 channels at
  four actual causal positions (49152 output words). These are pure
  operator replays of genuine source operands, not full-model/profile,
  GPU/FLA or27B numerical acceptance. Initial chunk64, coefficient exp/
  sigmoid/softplus, ordinary RMS and eager attention remain open.
- [x] **Composed verification:** complete isolated check1202 Rust passed/
  0failed/69ignored/248 suite runs plus18Python/release/installer/Nix.
  Strict CUDA+HF-binding+portable, Vulkan serving and CUDA-qualification
  Clippy passed; CPU-free original binding6 and CPU serving22 passed.
  Both approved original0.8B/2B cache-direct/HF-import RELEASE routes
  retain all248320 logits/all42 domains, source lifetime and reclamation.
  Independent long-context GGUF GDN divergence remains a separate required
  gate in [numerics-and-context](../numerics-and-context/TODO.md).

### 9815504 — original HF roles and closed CPU projection/reducers

- [x] **Original HF source roles and closed CPU profiles:** authentic rank/axes,
  raw source dtype and tied/untied heads bind to the same loaded owner;
  Safetensors output/input rows remain untransposed. Typed original-HF
  metadata carries the actual config/index/bundle and independent state
  geometry. Its execution/session/checkpoint-v1 entry points refuse before
  allocation/backend/I/O; metadata is not an executable-model promotion.
  Explicit Torch CPU AVX2 BF16 projection diagnostics retain the pinned
  64-lane FMA/reduction order and separate state/trace schema; the original
  scalar/GGUF profiles remain distinct. Actual original .8B layer0 QKV
  is exact6144/6144 for each of tokens11,353. Closed FP32 width128 L2 and
  key-axis reducers pass authentic compact bitwise goldens and adversarial
  head/order/finite/overflow cases. Real attention-input norm observations
  now cover both full and GDN layers. Focused composed suites185/0/2ignored,
  CPU-free binding8/0, strict CPU/CUDA/Vulkan/qualifier Clippy and full
  isolated check1164/0/69ignored/245suites+18Python passed. Both approved
  original .8B/2B cache-direct/HF-import release routes remain exact full
  logits/all42. Full original HF mathematics remains UNQUALIFIED.


### f26232e — authentic tied original output heads

- [x] **Original HF tied output head:** verified `tie_word_embeddings`
  selects the original embedding or independent `lm_head` projection;
  no alias tensor or fallback source. Source-free authenticated tied/untied
  fixtures test opposite-sign independent heads, exact F32/BF16 diagnostic
  logits, immutable source identity and final lease0. Full isolated gate:
  1148 Rust passed/0 failed/69 ignored/245 suites,18 Python. Both approved
  original0.8B/2B cache-direct/HF-import release routes retain exact full
  logits/all42. This fixes the diagnostic head; no trained HF promotion.

### 1c0bb41 — pinned numerical reference seam

- [x] **ME-P0 pinned original numerical reference gate:**
  extend one immutable source owner with canonical source-bundle
  SHA256 over pinned index and all authenticated shard bytes.
  Capture a bounded subset of original Qwen GDN, attention, FFN
  and logits through shared PlanObservation, with opt-in 32MiB
  private trace and a single selected GDN recurrent state layer.
  Strict typed independently SHA256-pinned JSON comparisons bind
  config/index/bundle, exact stage order/geometry/position/dtype,
  detect first mismatched element, and distinguish truly bit-exact
  BF16 output from bounded, tolerated FP32 state deviations.
  Source-free adversarial tests verify same-index/different-weight
  digest changes, duplicate/missing/reordered reference content,
  bad token/source/dtype, selected GDN state and immutable roots.
  Fix full-model BF16 residual result-cast omission by reusing
  its source-typed existing residual binary operator.
  This stage DOES NOT prove independence merely because a
  reference JSON asserts trained-framework origin.
  Complete isolated scripts/check.sh passed 1,135 Rust tests, 0 failures,
  69 intentionally ignored across 238 suites plus 18 Python fixtures,
  release CLI/installer and CPU numeric comparators. Strict default and
  composed CPU/cache/Qwen/acquisition Clippy -D warnings pass.
  Independent approved Qwen3.5 .8B/2B release cache/direct 17.45s and
  HF-import 21.97s preserve exact full 248320 logits, all 42 StateRoot
  domains, two-token independent sessions and source/lease correctness.
  Offline Nix source-integrity passed with the checked trace files.
  No trained Qwen3.8 reference or Torch/FLA runtime was accessed.

### 6d74f76

- [x] Qwen3.8 27B and Gemma4 E2B/26B configuration, tensor and source-index contracts; no new trained execution, tokenizer or checkpoint loading.

### Source contracts — 023703f

- [x] Qwen3.8 metadata/shard roles and CPU-free Gemma4 family contracts,14 Gemma tests and official metadata/config cases passed within metadata scope. No tokenizer, new learned weights, physical shard-header binding or trained inference follows.
- [x] Preserve Qwen/Gemma source axes, metadata precision and routing/KV facts in the [model semantics reference](../../docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md) and [Gemma technical contract](research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md). The executable-source4GiB cap remains.

### 93a5622 — original verified immutable source shard owner

- [x] **ME-P0 LS-B01–B05, verified owned sharded-source allocation:**
  implement `SourceWeights::prepare_verified_shards` in the existing
  artifacts owner with exactly opened original Safetensors file
  descriptors, caller-expected index SHA256 and whole-shard SHA256/length,
  one original SafetensorsIndex parser and checked header name→shard,
  dtype/shape/offset/payload binding. Preflight limits and reserve whole
  captured file allocation plus a conservative metadata envelope via the
  original caller-attested host `ResourceArbiter` before copying. Reparse
  exact owned bytes, compare authenticated headers against preflight
  (including same-length mutation) before issuing the single original
  SourceIdentity. Arc owner lifetime pins all original slices and RAM
  charge; default GGUF `SourceWeights::open` keeps the 4GiB cap and
  original Qwen execution path.
  10 source-only integration tests pass: positive F32/F16/BF16, complete
  index closure, foreign tensor metadata rejection, wrong SHA/length,
  missing/extra/duplicate/wrong shard, same-descriptor pathname
  replacement, original inode mutation, verified copied immutability,
  multiple admitted/shared original leases and exact resource rollback.
  Sparse >5GiB header tests refuse before reads under both 4GiB
  default and physically insufficient explicit >4GiB budgets.
  **No actual >4GiB weight load, SSD streaming, trained original
  Qwen27B/Gemma math, tokenizer or physical GPU support is claimed.**

### b796a2e — original Qwen text source geometry and CPU value binding

- [x] **ME-P0 original Qwen3.8 source/value binding (small original
  format, not trained 27B):** bind caller-authenticated original
  QwenTextConfig SHA256 and pinned indexed-source SHA256 on the *same*
  immutable SourceWeights allocation. Check every ordinary-text
  name and original [output,input] tensor shape/encoding, including
  the untied output head; distinguish source extra vision/MTP from
  unregistered text roles. Reuse the existing CPU source MatVecRegion
  for HF packed F32/F16/BF16 output-first matrices with no transpose,
  plus the existing embedding/parameter-vector decoder through a
  source-bound QwenOriginalCpu façade. Small complete 4-layer hybrid
  original-format integration tests and negative hash/shape/missing-
  head/source-provider tests pass. Oversized HF source matrices
  refuse before the optional accelerator is invoked (observed no-dispatch).
  The complete frozen isolated
  `CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=4 python3 scripts/native-gpu.py -- bash scripts/check.sh`
  passes 1,103 Rust tests, 0 failures, 69 ignored across 238 suites,
  plus 18 Python namespace fixtures, strict lint, installer/Nix
  formatting and CPU numeric selftests.
  Both independent Qwen3.5 0.8B/2B original trained
  source-parity release routes pass AFTER the final safety guard:
  cache/direct 16.70s and HF-import 22.88s, each full 248320-vocabulary
  logits, all 42 StateRoot domains, two tokens, independent sessions
  and lease/mutation/reclamation exact. Default and
  acquisition/cache-CPU strict `cargo clippy --locked --offline
  --all-targets -- -D warnings` checks also pass. The original
  GPT-family GGUF CPU and session path is unchanged.
  Does NOT run trained 27B, create a Qwen session, implement
  grouped GDN permutations, or stream SSD.

### b11e58c — original source-bound Qwen analytical one-layer proposals

- [x] **ME-P0 original Qwen3.8 analytic one-layer operators:**
  source-bound ordinary zero-centered RMS gamma (1+weight),
  HF head-interleaved full Q/gate projection, per-head Q/K norm,
  source-configured partial RoPE, 24Q/4KV grouped lookup,
  QK/softmax/AV/sigmoid/out projection and candidate KV slabs under a
  source-and-layer-bound immutable `OriginalFullPrefix`. Source GDN
  four-tap causal conv and SiLU, exact 16→48 repeat_interleave of
  original Q/K, per-head L2, stored A_log→-exp(A_log),
  dt_bias/softplus/sigmoid beta through the existing coefficients and
  recurrent step, output GDN gated norm/out projection. An immutable
  `OriginalGdnPrefix` holds exact source/layer and private tentative
  conv/recurrent state, never replacing SessionAuthority. Source FFN
  post-attention RMSNorm, SwiGLU and residual reuse old math.
  Small independently derived analytical checks include zero-centered
  norms, 16→48 head signed-zero mapping, 24Q/4KV GQA six-query
  grouping, ln2 decay beta0.5/gain0.5, full attention gates/partial
  RoPE, GDN two-token private repeat/branch, source identity mismatch,
  finite and dimensional errors. The original 8K diagnostic bound and
  original default GGUF behavior remain. **No trained HF BF16 intermediate
  rounding, full layer/model StateRoot, tokenization, actual 27B learned
  weights or GPU/SSD support claimed.** Strict source-config-specific
  numerical reference and official checkpoint tests remain open.
  Final isolated `CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=4
  python3 scripts/native-gpu.py -- bash scripts/check.sh`
  passed 1,111 Rust test executions, 0 failures, 69 ignored across
  238 suites, plus 18 Python namespace fixtures, release CLI/installer
  and CPU numeric-comparator scripts; strict default and composed
  CPU/cache/Qwen/acquisition Clippy `-D warnings` passed.
  Actual offline Nix source-integrity passed. Two independently run
  Qwen3.5 .8B and 2B trained-source release routes remain exact:
  cache/direct 17.36s and HF-import 22.49s, each original complete
  248320 logits/42 StateRoot domains/two tokens/source leases.
  This diagnostic-only milestone is recorded in signed commit b11e58c.

### 6329cff — source-bound Qwen one-layer TaskCoordinator

- [x] **ME-P0 source-bound original Qwen StateRoot admission
  (one-layer diagnostic only):** the sole existing TaskCoordinator
  now supports an opt-in original immutable source identity plus
  a unique coordinator/session ID while retaining its generic
  publication API. A stateless source-bound one-layer bridge maps
  canonical ForwardPlan Conv/Recurrent/Kv StateSlots to versioned
  GDN or full-attention StateRoot domain bytes, with exact model,
  epoch/session, layer, root, schema and frontier verification.
  Immutable source-pinned numerical proposals publish via the
  existing TaskCoordinator only after complete finite-domain
  preparation, 8K token/64MiB diagnostic caps and early next-KV
  admission. Independent tests cover GDN two-domain and causal
  attention KV commit, abandoned and stale competing steps,
  previous immutable roots, corrupted/nonfinite state refusal,
  source/session/schema mismatch and generic coordinator parity.
  There is NO separate multi-layer token loop, model scheduler or
  new state issuer; this is not yet trained BF16 reference parity.
  Final isolated full scripts/check.sh passed 1,116 Rust tests,
  0 failed, 69 intentionally ignored across 238 suites plus
  18 Python namespace fixtures, release CLI, installer, shell/Nix
  formatting and CPU comparator selftests. Strict default and
  composed CPU/cache/Qwen/acquisition Clippy -D warnings passed;
  independently repeated Qwen3.5 .8B/2B release cache/direct
  17.11s and HF-import 22.27s retained exact 248320 logits,
  42 StateRoot domains, two tokens and source lease behavior.
  Offline Nix source-integrity passed before signing.

### e43ba4c — original Qwen full-model FP32 analytical forward

- [x] **ME-P0 full original-HF model analytical forward:** extract
  the one Qwen layer traversal from the existing GGUF forward_token,
  preserving its complete MathematicalBackend operator order.
  Use it also for original source-bound GDN/full-attention/FFN,
  each layer's private Conv/Recurrent/Kv state and residual output,
  and final RMSNorm/untied head. One opt-in TaskCoordinator
  owns **all** model state domains, not one root per layer.
  Validate all source identities/schema/finite bytes, 8K/128-layer/
  128MiB diagnostic bounds and complete logits before atomic
  publication. Tests: complete synthetic four-layer original
  checkpoint with seven state domains/two tokens, matching
  independent one-layer GDN, abandoned/competing/foreign session
  and late-corrupted state refusal, derived final logit ~8, and
  shared GGUF traversal ordering/fail-fast. The method is explicitly
  named `prepare_diagnostic_token_f32`: this is **not** trained BF16/
  FLA inference, production TaskDriver or an alternate runtime.
  Complete isolated scripts/check.sh passed 1,119 Rust test
  executions, 0 failed, 69 intentionally ignored across 238
  suites, plus 18 Python namespace fixtures, release installer/CLI,
  Nix/shell formatting and numeric comparator selftests.
  Strict default and composed CPU/cache/Qwen/acquisition Clippy
  -D warnings passed. Both independent original Qwen3.5 .8B/2B
  trained-source release routes preserve exact 248320 full logits,
  42 StateRoot domains, two tokens and source/session leases:
  cache/direct 17.88s and HF-import 22.59s, both exit0.
  Offline Nix source-integrity passed before the signed commit.

### aaf9ba6 — original Qwen BF16 source dtype diagnostics

- [x] **ME-P0 explicit original BF16 dtype diagnostic:**
  implement finite nearest-even BF16 rounding with signed-zero and
  overflow refusal; introduce optional BF16 source stages into the
  existing original Qwen source binder/CPU operators, without
  mutating the default FP32 path. Cast after ordinary FP32
  (1+gamma) RMSNorm, per-head Q/K norm, HF output-first
  projection, SwiGLU, residual, RoPE, BF16 QK matmul *and*
  scaling, post-FP32 softmax, attention value and gates.
  GDN follows BF16 conv/SILU, FP32 A_log/softplus, BF16 beta,
  FP32 recurrent state and BF16 core output, source gated RMS
  casts before gamma and at gated output. StateRoot schema
  variants disallow cross-dtype replay even for one allocation.
  Two-token four-layer synthetic BF16 whole-model integration
  plus source-independent NumPy BF16 bit-golden RMSNorm and
  gated RMSNorm, FLA two-step recurrent output/FP32 state
  oracle, sign/tie/overflows and F32 parity are required.
  This is explicit BF16 **diagnostics** only: NOT trained
  reference equivalence, a new model-run route or GPU/SSD.
  Source-independent NumPy BF16 goldens match exact bit patterns
  for ordinary/gated RMS and two-step GDN returned cores, with
  FP32 recurrent state tested within 2e-7. The full isolated
  scripts/check.sh gate passed 1,128 Rust test executions with
  0 failures and 69 intentional ignores across 238 suite runs,
  plus 18 Python fixtures, release installer/CLI and CPU numeric
  comparators. Rerunning on the final implementation still
  passes 1,128/0 across 238 suites. Both independent Qwen3.5
  .8B and 2B trained release routes retain complete 248320
  logits, all 42 StateRoot domains and source lease/mutation:
  direct16.26s and HF-import21.78s on the final source.
  Strict default/composed Clippy and Nix source-integrity pass;
  production model run is not enabled.

## Deferred — after Qwen/Gemma and Flash execution

- [ ] Qualify independently selected NanoJev-like calibrated decision
  model sources under the same model/source/cache/residency authority.
  Register finite choice/boolean/score or include/omit heads without
  assuming a specific research checkpoint. Validate calibrated
  probabilities and per-question source-bound state, batching, thresholds,
  accepted/rejected context records and decision-fallback semantics
  before enabling generic context-filter execution; pipeline check alone
  provides only typed static intent.

### 28 Oct 2026 — ordinary Qwen CUDA integrated, qualification-only

- [x] Source-derived ordinary .8B/2B CUDA execution is assembled under the existing ResidentProgram / ResidentInference owner: one call-free ForwardPlan, request-local materialization, owned cuBLAS projections, source-exact attention, arbitrary-row GDN, F32/F32/BF16 two-root state, one queue/flight/completion/quarantine path and the existing StateRoot publication authority. Prompt IDs, lengths, ordinals, packets, captures and recipe hashes do not authorize ordinary execution.
- [x] Source-free lifecycle/build gate passes: qualification ordinary tests, strict qwen35-cuda-qualification Clippy, plain qwen35-cuda, default and all-features checks. Explicit shutdown now requires unique model ownership, retires the BLAS provider/pool before lease release, verifies zero resident bytes/events, then closes the model namespace; source-free close-order tests cover managed allocations, opaque foreign charge and in-flight event retirement.
- [ ] Real current-source qualification remains mandatory before production routing: .8B natural/current-root parity including cached 47→50, physical fault/cancellation/retirement and real-model shutdown, then .8B 512/1K/2K/4K/8K and 16K/32K. Admit 2B contexts only where the exact two-root plan fits.
- [ ] Current physical blocker: the approved .8B source is now visible at `/home/pvl/.cache/abird/zerogravity/external-baselines/models/Qwen--Qwen3.5-0.8B/2fc06364715b967f1860aea9cf38778875588b17`; its 1,746,942,600-byte safetensor SHA256 is exactly `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. The transient `.agents/runs` native bundle was intentionally purged and no `cuda-kernels.json`/legacy `short-hf-native.json` bundle remains under the repo or user cache. Reacquire/regenerate the qualified native/reference bundle through the maintained capture path; do not restore deleted run directories or substitute another model source.

### 28 Oct 2026 — exact ordinary CUDA context admission matrix

- [x] Diagnostic source-semantic Qwen plans now feed the same production
  OrdinaryCudaAdmission analyzer, with no source IO, GPU allocation or execution
  authority. Under the unchanged 4608 MiB provider allowance inside the 5120
  MiB physical envelope, exact cold + two-root totals are:
  - .8B: 512=1,652,916,305 B; 1K=1,667,661,905; 2K=1,697,153,105;
    4K=1,756,135,505; 8K=1,874,100,305; 16K=2,110,029,905;
    32K=2,581,889,105. All fit admission.
  - 2B: 512=3,911,845,969 B; 1K=3,926,591,569; 2K=3,956,082,769;
    4K=4,015,065,169; 8K=4,133,029,969; 16K=4,368,959,569;
    32K=4,840,818,769. At this28Oct fully-resident checkpoint,512 through16K fit
    and32K exceeded4608MiB (4,831,838,208B) by8,980,561B. This historical refusal is
    superseded by current shared-source streamed admission; see the21Nov32K note above.
- [ ] These are fit/admission results only. Physical correctness, continuation,
  replay, faults and state-history qualification remain required for each cell
  before production use; .8B real-model qualification is blocked on a qualified
  native/reference bundle, not on model-source visibility.

### 28 Oct 2026 — ordinary CUDA source-free cancellation/fault ownership

- [x] Ordinary request cancellation is explicit at the resident owner: checks run
  before candidate-root allocation, before flight arming, between source nodes,
  after launch/completion, and immediately before commit. Cancellation on an
  armed flight returns through the existing ResidentSubmission Drop path, so
  completion becomes unknown, the service is fenced and original access/native
  owners are retained for quarantine; no alternate cancellation authority or
  root publication path exists.
- [x] Source-free lifecycle regression set passes: ordinary cancellation helper,
  independent model close/reload with global IDs/events, delayed event reader
  source/quota retention until actual retirement, unknown module release
  sibling fencing, explicit ordinary provider shutdown, strict cuda-cublas and
  qwen35-cuda-qualification Clippy, and all-features build.
- [ ] Real physical after-launch cancellation/fault and real-model shutdown
  remain required with the approved .8B source; source-free ownership success
  does not substitute for those device tests.

### 28 Oct 2026 — typed committed-root snapshot and canonical KV tail

- [x] Ordinary KV candidate planes are now fully defined inside the same model
  flight: each BF16 candidate key/value plane is zeroed, the committed prefix is
  copied exactly, then new rows are appended. Future KV tail therefore remains
  exact +0 instead of inheriting uninitialized allocation bytes.
- [x] ResidentSnapshot readback is physical-type aware. F32 roots decode as F32;
  BF16 roots widen exact BF16 bits to F32 for comparison, reject nonfinite
  encodings, derive active KV elements from typed element count/capacity, and
  require the untouched physical tail bytes to be zero.
- [x] Typed snapshot unit tests, exact admission matrix, strict cuda-cublas and
  qwen35-cuda-qualification Clippy, and all-features build pass.
- [ ] This provides the committed-root comparison surface for the real .8B
  47→50 parity harness; it does not substitute for the blocked physical run.

### 28 Oct 2026 — cached47→50 two-process real-parity harness ready

- [x] Qualification-only phase 1 captures the approved historical current-source
  .8B path at frontiers 47→48→49→50, including full 248320 logits, greedy
  ID/max bits, and all 42 canonical state domains. Reference KV checks exact
  future +0 and BF16-widened F32 semantics. After explicit historical model
  shutdown, it writes bounded SHA256-protected host comparison evidence.
- [x] Same-process reference→ordinary was rejected during audit: the historical
  path loads cuBLAS, while ordinary bounded BLAS activation must precede every
  cuBLAS DSO mapping. Phase 2 therefore runs in a fresh process. It independently
  authenticates the approved source, fixed 512 context and provider paths;
  evidence cannot choose the plan, context, prompt or next token. Ordinary
  48→50 uses its own greedy feedback and stops at the first exact-parity failure.
- [x] Two ignored release-CUDA integration tests compile and strict-Clippy clean:
  ordinary_cached47_to50_capture_reference_evidence then, in a separate process,
  ordinary_cached47_to50_compare_reference_evidence. Both use the same absolute
  ZG_QWEN35_ORDINARY_PARITY_EVIDENCE path. Phase 1 additionally requires
  ZG_QWEN35_CUDA_KERNEL_DIR; phase 2 requires explicit ZG_QWEN35_CUBLAS and
  ZG_QWEN35_CUBLAS_LT. Source-free parity/evidence tests and all-features build
  pass. This is qualification infrastructure only.
- [ ] Execute both phases serially as soon as the approved .8B safetensor shard
  becomes visible to the connector. Do not download or substitute source.

### 28 Oct 2026 — ordinary RoPE switched to source-exact trig

- [x] Clean RTX 3060 qualification with explicit CUDA 12.9 headers/NVRTC
  reproduced a real legacy ordinary RoPE error at position 1:
  query[3] ordinary 0xc4dd vs source 0xc4dc (1 BF16 ULP).
- [x] Production ordinary execution no longer calls the legacy CUDA sincosf
  primitive. It now uses the existing source angle reduction, Arm-derived
  source sincos schedule, source rotary apply, and exact BF16 widen/pack
  transport under the same resident flight/status/completion owner.
- [x] Panic-free physical NVIDIA parity of the production raw rotary helper
  passes positions 0,1,47,48,49,50,511,512,1023,2047,4095,8191,16383,32767
  for query/key BF16 bits exactly.
- [x] Context admission totals were re-derived after the rotary scratch change;
  at that28Oct fully-resident checkpoint the fit matrix was unchanged (.8B through32K,
  2B through16K;2B32K refused). Current streamed-weight admission supersedes that
  refusal; see the21Nov32K note above.

### 28 Oct 2026 — ordinary owned-cuBLAS physical qualification harness

- [x] Added an isolated source-independent NVIDIA qualification for the exact
  ordinary owned-cuBLAS path at dynamic rows 1, 2, 17 and 64. It uses identity
  BF16 weights, verifies exact output bytes, retains the original resident
  flight/provider/pool owners, then explicitly retires the BLAS provider and
  verifies zero resident bytes/events before namespace close.
- [x] The harness compiles/discovers under qualification,cuda-cublas, strict
  Clippy passes, and all-features builds.
- [ ] Physical execution is currently blocked by provider identity, not code:
  the verifier is pinned to libcublas.so.12 bytes=105,140,976 SHA256
  d63456d94f1b8e2408a8a9538c8740eb474c9eba48a84f420b15e2e10fbcd048
  and libcublasLt.so.12 bytes=749,205,904 SHA256
  96ddf4891ca4f4ed1475966783a9185df2abd64a81c3cc713b96d036696fc541.
  Historical validated runs used
  /usr/local/lib/python3.12/dist-packages/nvidia/cublas/lib/, but those held
  DSOs are not visible through the current connector. The available Nix CUDA
  12.9.2.10 DSOs have different sizes/hashes. Do not repin or substitute them
  without an explicit source/provider qualification decision.

### 28 Oct 2026 — source-independent ordinary primitive numerical parity

- [x] Clean RTX 3060 physical parity against source-derived arithmetic passes
  ordinary .8B full-width RMS for rows 1, 2, 17 and 64, including exact BF16
  output bits and zero shared status.
- [x] Query-head RMS (8x256) and key-head RMS (2x256) from the real packed
  5120-row attention layout pass exact source parity for rows 1, 2, 17 and 64.
- [x] Ordinary FFN SiLU*up and attention sigmoid pass exact source SLEEF BF16
  parity for rows 1, 2, 17 and 64. The tested paths cover the production packed
  GateUp and attention-gate layouts.
- [x] These gates are source/model independent and do not replace the mandatory
  current-source full-model parity run. Together with the source-exact RoPE
  correction they remove the known primitive-level numerical drift before the
  blocked .8B 47->50 campaign.

### 28 Oct 2026 — ordinary residual-RMS physical source parity

- [x] Clean RTX 3060 physical parity passes ordinary residual-RMS for rows
  1, 2, 17 and 64 against source arithmetic, including the in-place BF16
  residual update, normalized BF16 output, and zero shared status.
- [x] The source-free harness is discoverable under
  qualification,cuda-cublas,qwen-source-qualification; strict combined Clippy,
  all-features, formatting and diff checks pass.
- [x] This closes the last ordinary RMS normalization variant with distinct
  alias/rounding semantics before the blocked current-source full-model run.

### 28 Oct 2026 — ordinary multiply and KV append physical qualification

- [x] Clean RTX 3060 qualification passes the production post-sigmoid multiply
  against source arithmetic exactly for rows 1, 2, 17 and 64, including BF16
  output bits and zero shared status.
- [x] Production KV append passes rows 1, 2, 17 and 64 at base 31/capacity 512:
  key/value BF16 payloads land in exactly [base, base+rows), all cache words
  outside that interval remain untouched sentinels, and shared status stays 0.
- [x] The harness is source/model/provider independent and strict
  qualification,cuda-cublas Clippy passes. It does not substitute for the
  blocked full-model state-history/attention continuation campaign.

### 28 Oct 2026 — ordinary embedding physical qualification

- [x] Clean RTX 3060 qualification passes the production .8B embedding gather
  at the exact 248,320 x 1,024 BF16 table extent for rows 1, 2, 17 and 64.
  Selected rows are populated through exact device subviews and gathered output
  matches the expected BF16 rows bit-for-bit with zero shared status.
- [x] Token ID == vocabulary is also qualified: the production kernel writes an
  all-zero output row and reports exactly STATUS_OUT_OF_RANGE.
- [x] This closes the remaining simple ordinary transport primitive that can be
  physically qualified without the blocked model/provider artifacts.

### 28 Oct 2026 — ordinary attention wrapper physical qualification

- [x] Clean RTX 3060 qualification passes the private production
  OrdinaryCudaAttention wrapper for rows 1, 2, 17 and 64 at base 31/capacity
  512 using authentic materialized .8B FlashAttention descriptors.
- [x] Candidate KV future tail is deliberately BF16-NaN poisoned. The wrapper
  widens only the active prefix, keeps shared status at zero, and matches an
  independently scheduled source-attention oracle bit-for-bit for every row's
  causal frontier base+row+1.
- [x] This qualifies wrapper prefix/row/layout/BF16 transport semantics in
  addition to the already source-derived attention arithmetic.

### 28 Oct 2026 — ordinary canonical GDN state transport physical qualification

- [x] Clean RTX 3060 qualification passes the production canonical state
  adapters ConvIn->ConvOut and RecurrentIn->RecurrentOut with exact round-trip
  bytes, zero shared status, and zero resident bytes/events before namespace
  close.
- [x] Conv transport covers canonical F32 BF16-widened roots <-> native BF16
  [frame,channel] layout; recurrent transport covers the exact F32 H/K/V <->
  H/V/K transpose.
- [x] A deliberately non-BF16 canonical conv root sets the transport fault bit,
  proving fail-closed validation rather than silently truncating malformed root
  state.

### 28 Oct 2026 — generic ordinary GDN runtime physical qualification

- [x] Added and ran a source/model/provider-independent RTX 3060 smoke for the
  production parameterized GDN runtime with the exact ordinary stage tuple.
  Initial prefill rows 1, 2, 17 and 64, continued prefill frontier 64 / rows 17,
  and cached decode frontier 71 all execute both convolution and recurrent
  partitions successfully with zero-fixture outputs.
- [x] The smoke found a real cached Gated launch-geometry bug before the
  full-model campaign: the retained cached PTX writes 128 BF16 outputs per
  block and immutable original metadata for PTX SHA a97d127b... records grid
  [16,1,1], while the parameterized runtime launched [4,1,1]. That wrote only
  512 of the declared 2,048 BF16 cached Gated outputs.
- [x] Cached Gated now launches [16,1,1]; prefill keeps its source-derived
  rows/4 grid. A source-free regression pins cached [16,1,1] and 47-token
  prefill [188,1,1]. The physical zero-fixture now passes cached decode as well
  as every prefill/continued-prefill cell.
- [x] Strict qualification,cuda-cublas Clippy, all-features build, formatting
  and diff checks pass after the correction.

### 28 Oct 2026 — deterministic serial ordinary cached47->50 run wrapper

- [x] Added scripts/qualify-qwen35-ordinary-cached47-50.sh. It performs no
  acquisition, substitution, repinning, permission changes or GPU recovery.
  Before either process starts it requires explicit absolute paths and
  authenticates: the complete approved .8B HF source census from source08.json,
  the complete non-provider .8B native-kernel census from the checked-in bundle
  pins, the exact pinned libcublas.so.12/libcublasLt.so.12 SONAME/size/SHA
  identities, an explicit CUDA include view, NVRTC visibility, a fresh evidence
  path, and an idle NVIDIA compute queue.
- [x] The wrapper runs the existing two ignored integration tests in separate
  release processes, reference evidence first and ordinary comparison second,
  with --no-default-features and defaults of CARGO_BUILD_JOBS=8 /
  RAYON_NUM_THREADS=8. GPU idleness is rechecked between phases and after the
  comparison.
- [x] Release-mode qwen35_cuda integration-test cargo check passes for the exact
  qwen35-cuda-qualification feature surface. bash syntax/shell checks pass.
  Missing-env preflight is explicit/fail-closed.
- [x] Current-host preflight with valid CUDA 12.9/NVRTC paths performs no GPU
  work and refuses immediately because the available target/models/qwen35-0.8b
  directory is not the approved HF source tree (first missing member: LICENSE).
  This is expected and confirms the wrapper stops before provider/kernel/GPU
  execution when held artifacts are absent.
- [ ] When the approved source tree, pinned native bundle payloads and pinned
  provider DSOs reappear, use this wrapper with a fresh evidence path; no manual
  phase ordering is required.

### 28 Oct 2026 — ordinary parity evidence/restart hardening

- [x] Reference evidence publication is now crash-safe at the final filename:
  phase 1 writes/hashes/fsyncs a create-new sibling temporary file, atomically
  hard-links it into the create-new final evidence path, fsyncs the directory,
  then removes the temporary name. A partial phase-1 crash cannot publish a
  partial final evidence file.
- [x] Evidence publication has a source-free regression proving the final name
  is absent before publish, complete bytes appear at publish, and a second
  publisher cannot overwrite an existing final evidence file.
- [x] The serial wrapper now supports --compare-existing for deterministic
  phase-2 restart after a successful reference capture. It requires an existing
  regular non-symlink evidence file, reruns the complete source/kernel/provider/
  CUDA/NVRTC/GPU-idle preflight, then runs only the fresh ordinary comparison
  process. Corrupt evidence remains SHA/schema rejected before ordinary load.
- [x] Wrapper mode tests pass: compare-existing rejects missing evidence,
  fresh/preflight mode rejects an existing evidence path, and compare-existing
  with an existing file advances to artifact authentication. Release integration
  cargo check, strict qualification Clippy, parity unit tests, bash syntax and
  shell checks all pass with CARGO_BUILD_JOBS=8 / RAYON_NUM_THREADS=8.

### 12 Nov 2026 — unequal-frontier ragged prefill cohort experiment rejected

- [x] Evaluated extending the accepted ragged native prefill cohort so lanes
  could also carry independent committed bases/frontiers while still sharing
  only reduction-compatible row-independent projection GEMMs. The attempted
  surface preserved private state roots and per-lane `Step { rows, base,
  capacity }` values, and kept model identity out of the shared GPU contracts.
- [x] Generic scheduler/unit gates and qwen35-cuda compile gates passed, but the
  release physical CUDA parity test against two private singleton executions
  found a real exactness regression: lane/base64 retained the same greedy token
  ID but changed max-logit bits (`0x41c80000` cohort vs `0x41be0000` singleton)
  and diverged immediately in `Conv(2)` state (`0x3f3e0000` vs `0x3f3d0000`).
  The base0 lane remained exact (`0x41b20000` in both paths).
- [x] Rejected and fully reverted the unequal-frontier extension. The accepted
  same-frontier ragged-prefill implementation at `be1cd9e` remains unchanged.
  A future retry must first expose and qualify an explicit per-lane position/base
  primitive for every position-sensitive/stateful consumer; do not infer that
  projection compatibility alone makes independent-frontier cohorts exact.

### 12 Nov 2026 — wide stateless-row primitive retained; SiLU cohort consumer rejected

- [x] Separated the ordinary CUDA causal-call row bound from row-independent
  physical work. `Step` and `RowExtent` remain capped by `MAX_CAUSAL_ROWS=64`;
  the new `StatelessRowExtent { active, bound }` carries only checked physical
  row geometry and deliberately owns no source call, session, root, frontier or
  model identity. `silu_up_stateless` reuses the exact existing SiLU×up kernel
  and numerical contract with that model-neutral row extent.
- [x] Physical RTX 3060 qualification compared one stateless launch against the
  original sequence of <=64-row launches at active rows 65, 404, 512 and 513.
  Output bytes matched exactly in every case, including a deliberately injected
  BF16 +inf gate and the identical nonfinite status value `2`.
- [x] Evaluated the first serving consumer by concatenating same-frontier ragged
  prefill SiLU×up rows across B8 lanes. Correctness held at the public serving
  surface (all eight lanes repeatedly produced token ID 264), but the controlled
  non-LTO .8B benchmark on prompts 112..119 / output1 regressed: signed baseline
  `cffd78e` averaged 413.924 ms / 2232.294 input tok/s over 16 timed waves;
  candidate averaged 428.399 ms / 2156.866 input tok/s, about 3.5% slower in
  latency. The earlier short sample was noisy and did not reproduce.
- [x] Rejected and fully reverted the cohort consumer and its activation-arena
  plumbing. Retain only the independently qualified stateless-row primitive and
  tests for other models/operators whose row counts or launch economics differ.
  Any future consumer must prove its own exact semantics and measured end-to-end
  win; a lower dispatch count alone is not acceptance evidence.

### 12 Nov 2026 — stateless RMS cohort + retained GDN controls accepted

- [x] Extended the model-neutral `StatelessRowExtent` surface to RMS without
  widening causal `Step`/`RowExtent` or attaching model/session/root identity.
  `RmsReductionClass` authenticates the exact source reduction grouping
  separately from the physical row count; `rms_stateless` and
  `residual_rms_stateless` reuse that contract for row-independent work.
  The ragged prefill consumer only coalesces lanes when every original source
  call has the same reduction class and exact per-lane SSA geometry; otherwise
  it falls back to the existing private-lane execution. Bounded packed views
  provide stable physical ABI capacity without inventing padded mathematical
  rows.
- [x] Physical RTX 3060 qualification compares one stateless RMS launch against
  the original ragged causal sequence for lanes 47..54 (404 active rows,
  reduction width 32) and matches RMS output, residual-RMS output, in-place
  residual bytes, nonfinite status `2`, and inactive-tail sentinels exactly.
  A separate Qwen3.5-2B geometry case proves a one-row source reduction class
  can execute 65 physical stateless rows exactly with reduction width 512.
- [x] GDN `CacheIndices` control bytes are now a retained runtime-level table
  `[1,2,3,4]` uploaded once with the ordinary CUDA workspace. The reusable
  control API returns the exact retained byte offset (0/4/8/12 for slots 1..4)
  rather than a lossy boolean. Singleton ordinary execution skips a write only
  when its slot-1 control is retained at the bound offset 0; B4 cohort kernels
  reuse the complete retained table. Other request-varying controls remain
  request-local. The physical generic GDN runtime smoke passes initial prefill
  rows 1/2/17/64, continued prefill frontier64+17, and cached decode frontier71.
- [x] Public-serving output remained exact for B8 ragged .8B prompts 47..54 /
  output1: every lane repeatedly produced token ID 799. A clean warmed non-LTO
  run improved the signed `f92ed9a` baseline from 245.057 ms / 1648.594 input
  tok/s to 241.285 ms / 1674.370 input tok/s (~1.54% lower latency, ~1.56%
  higher throughput). An earlier 18-wave run had late baseline clock/thermal
  drift, so its means are not used; its medians independently agree at
  247.089 ms baseline vs 243.100 ms candidate (~1.6%). The measured candidate
  contains both shared overhead reductions, so the gain is intentionally not
  attributed to either optimization in isolation.

### 12 Nov 2026 — stateless gate primitives retained; ragged consumer rejected

- [x] Extended the existing ordinary-text sigmoid and multiply definitions onto
  the model-neutral `StatelessRowExtent` contract without adding new CUDA math,
  widening causal `Step`/`RowExtent`, or fusing graph nodes. The reusable
  `sigmoid_stateless` and `multiply_stateless` adapters invoke the exact existing
  kernels; the separately BF16-rounded sigmoid gate remains a real SSA value and
  cancellation/publication boundaries are unchanged. `attention_row_stride()` is
  exposed only as source-neutral physical geometry so other compatible model
  plans can bind the packed Q/G/K/V row without duplicating layout constants.
- [x] Physical RTX3060 qualification compares eight ragged causal
  sigmoid->multiply pairs at rows `[47..54]` (404 active rows) against one wide
  sigmoid followed by one wide multiply over a 513-row bounded ABI. Gate bytes,
  final output bytes, inactive tails and nonfinite status are bit-exact; an
  injected BF16 +inf produces the same status `2` on both paths.
- [x] Rejected selecting these primitives in the current ragged-prefill cohort
  hot path. Same-tree non-LTO public 2B B8 prompts47..54 with16 outputs preserved
  all 128 generated IDs (`264` in every lane) but showed no repeatable gain:
  baseline/candidate means were651.620/655.472ms in one order and
  651.217/650.860ms in the reverse-side sample. Across both, baseline averaged
  651.419ms versus653.166ms candidate (~0.27% slower). The cohort adapter was
  fully removed; retain only the independently qualified primitives/tests for
  another model, graph or execution geometry where the launch economics differ.

### 12 Nov 2026 — stateless Q/K head-RMS primitives retained; ragged consumer rejected

- [x] Extended the existing ordinary-text query/key head-RMS definitions onto
  the model-neutral `StatelessRowExtent` contract without adding CUDA math or
  carrying source/model/session/root/position policy. The original causal
  `RowExtent` entrypoints now delegate to `query_head_rms_stateless` and
  `key_head_rms_stateless`; head geometry, packed-attention offsets/strides,
  BF16 arithmetic and nonfinite status remain the exact existing kernels.
- [x] Physical RTX3060 qualification compares eight ragged causal Q/K RMS pairs
  at rows `[47..54]` (404 active rows) against one wide Q-RMS plus one wide
  K-RMS over a 513-row bounded ABI. Query bytes, key bytes, inactive tails and
  status match bit-for-bit; an injected BF16 +inf in query gamma produces the
  same status `2` on both paths. This keeps the wider primitive available to
  another model/graph/execution geometry without selecting it here.
- [x] Rejected selecting those primitives in the current ragged-prefill QK
  consumer. The temporary adapter widened only Q/K normalization; each lane
  retained its original authenticated base, grouped contiguous rotary call and
  gate alias. Same-tree non-LTO public 2B B8 prompts47..54 +1 output preserved
  all eight token IDs (`264`) exactly, but paired means were only
  236.410->235.663ms in the first order (~0.32% faster) and
  235.502->240.379ms after reversing order (~2.07% slower; candidate median
  237.659ms vs baseline235.704ms). Across both orders the candidate averaged
  ~0.88% slower. The production cohort adapter and temporary runner were fully
  removed; retain only the independently qualified shared primitives/tests.

### 12 Nov 2026 — exact independent decode reductions + reusable B2/B4/B8 row kernels

- [x] Fixed a cached-decode cohort correctness bug at the shared ordinary-CUDA
  projection layer. The old path materialized one synthetic B8 source call for
  row-independent projections, then selected arithmetic from that widened row
  count. Several source reductions are deliberately row-count-sensitive, so B8
  could silently change the authenticated B1 contract (for example
  LaneStrided/LaneBlocked vector reductions becoming Ordered, InterleavedPair or
  RoundedSegments). `OrdinaryCudaProjection::independent_operation` now derives
  and requires the same reduction independently from every original source call;
  `enqueue_independent_rows` widens only the physical GEMM rows. Ragged prefill
  reuses the same primitive. No model, session, root or scheduler identity was
  added to the GEMM contract.
- [x] Retained reusable exact row primitives rather than special-casing Qwen.
  B2/B4/B8 inner-major LaneStrided now supports both exact 16x256 and 16x512
  reduction families, using the existing generic row-major->inner-major BF16 row
  transport. Added exact B2/B4/B8 LaneBlocked<32,32> shared-weight kernels that
  preserve each row's original contiguous 32-term accumulation and warp
  reduction tree. The cohort's hidden-width staging lease is now named generic
  `row_scratch`; the final head and any compatible independent projection reuse
  it serially. Cold CUDA preparation covers the retained families so partial
  cohorts do not pay first-use compilation.
- [x] Physical RTX 3060 qualification proves widened physical execution preserves
  B1 arithmetic byte-for-byte for rows 2/4/8 across LaneStrided<16,512>,
  LaneStrided<16,256>, LaneBlocked<32,32> and RoundedSegments<1216>, with clean
  status. A separate physical qualifier proves row-major versus packed
  inner-major LaneStrided parity for rows 2/4/8 and terms 256/512. These are
  source/model-neutral CUDA primitive tests, not serving-token proxies.
- [x] Public serving integration agrees with the exact contract. On Qwen3.5-2B
  prompts 47..54 with 16 outputs, exact B8 matched the native_rows=0 sequential
  8x16 token trajectory (ID 264 throughout). The first exact implementation was
  1116.5 ms / 114.6 output tok/s; reusing inner-major 16x512 reached ~755.7 ms /
  169.4 tok/s; adding exact 16x256 support recovered a stabilized 684.5 ms /
  187.0 tok/s. The old synthetic-reduction same-binary reference was 674.3 ms /
  189.8 tok/s, so exact arithmetic recovered nearly all of the previous speed
  without restoring the numerical bug. Repeated runs showed host/GPU variance
  (late warmed waves around 693 ms), so no smaller residual is claimed as a
  stable regression yet.
- [x] Qwen3.5-.8B cross-width serving also remained consistent: B8 produced the
  same 8x16 ID-264 trajectory as B4 while improving a warmed sample from about
  700.8 ms / 182.6 output tok/s to 562.7 ms / 227.5 tok/s. A separate
  native_rows=0 .8B attempt hit the pre-existing source-call shutdown owner
  fence before a wave and is not used as numerical evidence; the physical B1
  byte-parity qualifiers plus B4/B8 integration parity cover this checkpoint.
  Do not restore synthetic widened-call reduction selection for speed; future
  decode optimizations must preserve each original call's arithmetic contract.

### 13 Nov 2026 — cached-GDN B8 gated primitive retained; serving consumer rejected

- [x] Retained the reusable cached-GDN gated batch primitive at both B4 and B8
  without widening recurrent/cache ownership. `prepare_batch_cached` and
  `CachedGatedBatch` reuse the same pinned cached-GDN gated source/PTX and exact
  BF16 arithmetic; only the checked physical row/grid/scalar extent changes.
  The existing five-slot GDN cache contract remains untouched, so private
  convolution/recurrent state is still processed in B4 groups. No model,
  session, root, frontier or scheduler identity was added to the primitive.
- [x] Added independent primitive qualification rather than relying on serving
  tokens. Host coverage proves B4/B8 share the retained entry/source/PTX and
  reject unqualified widths. Physical SM86 RTX 3060 qualification compares one
  B8 launch against two offset B4 launches and matches both the complete gated
  BF16 output and FP32 `rstd` bytes exactly (`CACHED_GDN_GATED_B8_PASS`).
- [x] Rejected the current ordinary-CUDA B8 serving consumer after controlled
  same-profile, reverse-order A/B on Qwen3.5-2B (prompt49, B8, 16 output tokens,
  non-LTO/opt1/codegen64). All lanes and both binaries produced the same 16-token
  trajectory. Candidate-first measured 720.318 ms versus signed-`b191fc6`
  baseline 729.908 ms (~1.31% faster), but reverse order measured baseline
  701.770 ms versus candidate 768.108 ms (~9.45% slower). Across both orders the
  baseline averaged 715.839 ms versus candidate 744.213 ms (~3.96% slower).
  The production cohort adapter and B8 cold-precompile selection were reverted;
  retain only the independently qualified B4/B8 primitive/tests for another
  model, graph or execution geometry where the launch economics justify it.

### 13 Nov 2026 — lane-blocked inner-major GEMM experiment rejected

- [x] Evaluated an exact inner-major input specialization for the existing shared
  B2/B4/B8 `LaneBlocked { lanes:32, terms:32 }` GEMM family. The candidate used
  one naturally aligned 4/8/16-byte input load per inner position while preserving
  every row's original contiguous 32-term accumulation and warp reduction tree.
  Physical RTX 3060 qualification at the captured 32x1024 geometry matched the
  accepted row-major B2/B4/B8 outputs and status bit-for-bit.
- [x] Rejected the specialization before any serving integration because it did
  not provide useful primitive-level economics. B8 row-major measured
  27.696/28.328 us across forward/reverse timing passes; prepacked inner-major was
  effectively flat at 27.601/27.706 us, while the required row-major->inner-major
  pack plus GEMM regressed to 52.226/51.749 us. The kernel/selector/qualifier and
  timing harness were fully removed. Keep the accepted row-major shared-weight
  B2/B4/B8 LaneBlocked primitive; revisit only if an upstream producer already
  owns the activation in inner-major form and profiling shows material value.

### 13 Nov 2026 — measured 2B B8 decode projection concentration + occupancy rejections

- [x] Traced one genuine Qwen3.5-2B B8 cached-decode traversal after each
  original-call reduction had been authenticated, then removed the trace. Across
  24 layers the large repeated families are: 24x B8 `2048x2048`
  LaneStrided<16,256> inner-major, 24x `12288x2048` LaneStrided<16,512>
  inner-major, and 24x `2048x6144` RoundedSegments<2048> row-major. Eighteen
  layers additionally use `8192x2048` Ordered plus the small `32x2048`
  LaneBlocked<32,64>; the other six use `5120x2048` LaneStrided<16,512>.
- [x] Timed those exact accepted physical families on the RTX3060, including the
  existing row-major->inner-major transport for LaneStrided. Forward/reverse
  per-call timings and projected per-token totals were: Ordered8192
  134.461/125.412us (2.420/2.312ms across18); Rounded2048x6144
  110.392/113.886us (2.649/2.733ms across24); LaneStrided12288 terms512
  240.718/240.575us (5.777/5.774ms across24); LaneStrided2048 terms256
  52.170/52.312us including pack (1.252/1.255ms across24); LaneStrided5120
  terms512 98.868/98.523us (0.593/0.591ms across6); LaneBlocked32 terms64
  28.406/28.362us (0.511/0.511ms across18). Thus the 12288-column B8
  LaneStrided<16,512> family alone accounts for ~5.78ms, about44% of these
  measured recurrent projection costs; its pack overhead is effectively lost in
  the noise, so the kernel itself is the current dense-projection target.
- [x] Rejected changing only the B8 LaneStrided CTA width. Temporary 64- and
  256-thread entries preserved the exact 16-lane/512-term per-row arithmetic and
  matched the accepted 128-thread kernel byte-for-byte with zero status. At the
  dominant 12288-column shape a long repeat gave accepted259.909/267.291us,
  CTA64 255.761/260.339us and CTA256 264.834/260.751us, only a small CTA64
  advantage. It did not generalize: at8192 columns accepted161.000/174.795us
  versus CTA64 175.717/174.581us, and at5120 accepted97.866/110.863us versus
  CTA64 112.923/99.874us; order effects crossed. The candidate entries and
  timing harness were fully removed rather than adding width-specific selector
  complexity for an unstable ~2% result.
- [x] Rejected a two-warp/32-column `RoundedSegments<2048>` K64 tile intended to
  halve the accepted four-warp/64-column CTA shared-memory footprint. Patterned
  physical qualification at B8/256x6144 matched output/status bit-for-bit and
  preserved every MMA and BF16 segment-rounding boundary, but the real
  2048x6144 timing was flat: accepted116.608/116.555us versus M32
  118.163/116.506us. Candidate staging/kernel/test code was fully removed.
- [x] Rejected a paired-BF16 unpack specialization for the dominant B8
  LaneStrided<16,512> inner-major kernel. The candidate formed both exact FP32
  bit patterns directly from each packed 32-bit BF16 pair while preserving all
  FMAs and reduction edges. Patterned physical output/status matched exactly,
  but 12288x8x2048 timing was flat: accepted256.103/262.027us versus candidate
  258.633/259.709us. The helper/kernel/test were fully removed.
- [x] Ruled out streamed source-page transport as the current CUDA2B B8 hot
  path. A temporary production decode probe (removed immediately after the run)
  reported `streamed=false`, resident uploaded bytes=4,025,926,508 before the
  B8 decode, and upload delta=0 for the complete decode traversal. The 4608MiB
  provider cap therefore retains this 2B profile's weights; CUDA's serial 1MiB
  source-page checkpoint path is important for larger streamed profiles but is
  not responsible for the present 2B decode gap.
- [x] Measured the complete warm B8 cached-decode GPU traversal with a temporary
  device-event envelope, then removed the probe. After the first compile/warm
  traversal, genuine2B B8 decode stayed around25.0--27.4ms per token (about
  25.5ms typical). The separately measured dense projection families account
  for about13.18ms (~52%) of that device time; the24x12288x2048
  `LaneStrided<16,512>` inner-major family alone contributes about5.77ms
  (~23% of the complete GPU traversal). This confirms the shared GEMM is a
  material hot path without claiming it explains the whole remaining gap.
- [x] Rejected three further exact B8 `LaneStrided<16,512>` inner-major load/
  scheduling variants after same-device physical qualification. Warp-sharing
  each packed B8 activation between the two16-lane groups in a warp preserved
  output/status exactly but regressed the dominant12288x8x2048 kernel from the
  accepted ~193--254us thermal/DVFS range to ~626--647us. Computing two output
  columns per16-lane group to reuse each packed activation also stayed exact but
  measured ~405us. Reducing the32-item loop to `#pragma unroll 8` stayed exact
  but lost the accepted fast passes (~228--257us versus ~193--254us) and showed
  no stable gain. All candidate kernel/timing code was removed. Keep the
  accepted generic inner-major primitive; further work should target another
  measured decode region rather than add shape-specific selector complexity.
- [x] Profiled the remaining warm CUDA2B B8 decode by shared ordinary-CUDA
  operator family after removing projection time. Across the18 GDN layers / two
  private B4 groups, GDN recurrent was the largest remaining region at about
  6.17ms/token, followed by KV append ~2.85ms, GDN convolution ~1.86ms,
  QK/RMS/rotary ~1.60ms and flash attention ~1.32ms. A second temporary probe
  split the GDN recurrent region into decode core ~2.93ms, recurrent export
  ~2.33ms, recurrent import ~1.96ms, gated output ~0.66ms and certification
  ~0.61ms. Both probes were removed; generated IDs stayed exact.
- [x] Evaluated a model-neutral padded-shared-memory32x32 U32 transpose for
  `StateTransport::{RecurrentIn,RecurrentOut}`. The candidate preserved the
  canonical/native bit mapping and status exactly and improved isolated warm B8
  recurrent import/export by roughly13%/12% (~0.55ms total per decode), but it
  did not survive sustained public-serving qualification. Equal-temperature
  short runs were noisy; the longer12-wave controlled run made the rejection
  clear: accepted naive transport reached178.149 mean /179.772 median /179.207
  trimmed tok/s, while tiled transport reached170.336 /176.044 /173.483 with
  deeper late-run stalls. All production tiled-kernel/grid and benchmark code
  was removed. Keep the existing exact transport implementation; do not trade
  isolated copy timing for worse end-to-end serving stability.
- [x] Strengthened reusable transport qualification while rejecting the tiled
  consumer. The physical `StateTransport` qualifier now compares the imported
  recurrent native plane directly against the CPU `source_index` oracle before
  also checking the canonical round trip, so two identical wrong involutions
  cannot cancel. Native grouped-transport qualification now retains a frozen
  scalar-index per-row CUDA oracle separate from the production transport
  source, preventing a future optimized implementation from becoming its own
  physical reference. The strengthened ordinary NVIDIA qualifier passes. The
  broader grouped release qualifier remains independently blocked on l5 by its
  existing `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` native-SDK mismatch; no grouped
  numerical/performance claim is inferred from that environment failure.
- [x] Retained the wider ragged private-B8 cached-attention primitive without
  re-enabling the previously rejected CUDA2B consumer. `Bf16CausalAttentionBatch8`
  owns only physical geometry and eight private K/V bindings; model/session/root
  admission remains upstream, matching the retained B4 boundary. Its exact
  physical oracle compares every lane against an independent accepted B1 launch:
  bases `[0,1,7,17,31,63,95,127]` passed with zero BF16 mismatches and status=0;
  the refactored B4 oracle also re-passed bases `[0,17,63,127]` bit-for-bit.
  Supporting this cleanly widened the shared closed CUDA static-scalar packet from
  8 to 16 typed 64-bit words; it remains fixed-size/aligned and rejects a 17th
  field. Do not select B8 for the current 2B hot path without new end-to-end
  evidence: the earlier controlled consumer test (~0.74%) overlapped run noise.
- [x] Rejected compiler-occupancy retuning of the retained cached-GDN B4 decode
  core. A physical patterned-state harness changed only the CUDA
  `__launch_bounds__(32, minBlocksPerSM)` hint while keeping the complete frozen
  inline-PTX body, scalar ABI, grid and buffers unchanged; candidates at 8/16/24
  blocks/SM matched both recurrent-state and core output bytes exactly. Forward/
  reverse 160-launch timings were baseline 47.685/47.366 us, min8 47.726/47.313,
  min16 47.888/47.507 and min24 48.053/47.272. The min8 average is effectively
  identical to baseline (~47.52 us), while stronger occupancy pressure is slightly
  worse. The temporary candidate/source/timing harness was removed; keep the
  retained source unchanged and target different GDN work rather than register
  pressure hints.
- [x] Retained reusable private-state cached-GDN B4/B8 primitives without changing
  the accepted arena-backed B4 consumer. A first generalized ABI was numerically
  exact but slowed the live B4 core in a same-process old/new A/B (old
  53.175/48.973 us forward/reverse versus generalized 58.322/59.057 us), so that
  production ABI change was rejected and the original one-scalar source/argument
  packet was restored byte-for-byte (SHA256 `e0bd77f...`). The retained private
  specialization is derived fail-closed from that frozen arithmetic source and owns
  only physical row/state binding: explicit native H/V/K prior/candidate handles,
  B4/B8 grid geometry and the original decode scale. It carries no model/session/
  root/scheduler policy and leaves canonical<->native transport available as a
  reusable boundary primitive. RTX3060 patterned-state qualification imports the
  same canonical B4 roots into both paths and matches core plus all exported
  canonical candidate states bit-for-bit; the canonical import+core+export path
  measured301.431/303.228 us versus direct private59.677/59.536 us. Independent
  B8 qualification also matches two private B4 launches byte-for-byte across core
  and all eight candidate states while one B8 core measures76.842/78.676 us versus
  two B4 cores118.570/129.384 us (~35-39% faster). Keep both reusable primitives,
  but do not select direct-private serving yet: ordinary resident recurrent roots
  are canonical F32 while the cached core consumes native H/V/K-transposed state.
  Persistent native CUDA roots/checkpoint/export semantics need separate
  qualification before removing that boundary from the live decode loop; the B8
  result is a physical opportunity, not an end-to-end serving claim.
- [x] Qualified in-place private recurrent-state mutation as a reusable property of
  the retained private cached-GDN primitive. The private kernel reads each lane's
  complete native H/V/K prior slice before its terminal stores, so prior/candidate
  may be the same exact handle without changing the frozen arithmetic source or
  ABI. RTX3060 physical B4 qualification against the canonical
  import->core->export pipeline remained bit-exact with the aliased private buffer
  (full core plus exported canonical state); the transport pipeline measured
  348.127/319.051 us forward/reverse versus direct in-place 62.804/64.425 us in
  this run. Independent B8 in-place qualification matched two out-of-place B4
  launches bit-for-bit across core and all eight recurrent states, while one B8
  measured 83.883/82.486 us versus two B4 144.963/134.889 us. This grants only
  the physical alias property. Canonical roots remain authoritative; serving may
  exploit a derived native cache only when it is keyed to the exact committed
  root, invalidated before mutation and retagged after successful publication.
- [x] Retained a model-neutral exact-root derived-state cache primitive while
  rejecting its first ordinary-CUDA GDN consumer. The shared cache is keyed by
  `StateSlot` + opaque backend encoding + physical layout + exact committed
  `RootBinding`; it is bounded to256 entries/session, treats busy/capacity/poison
  as a cache miss and invalidates abandoned mutable uses. Retagging is strictly a
  normal forward transition: same source/session/epoch, exactly `root+1`, and a
  strictly advanced frontier. Restore/reset/replacement timelines therefore cannot
  reuse a derivative. `PreparedInference` keeps canonical Ready outputs exact and
  separately requires every retained derivative as a completed-Write suffix in the
  same `ResidentReady`, so initialized-but-stale bytes cannot be retagged. The full
  default GPU lib suite passes134/134 non-ignored tests, all-target check passes,
  and the RTX3060 physical lifecycle qualifier passes exact-root hit/busy/retag/
  abandon/reallocate behavior. Canonical state remains the sole checkpoint/rollback/
  publication authority. The current GDN adapter was
  removed after a same-binary non-LTO public0.8B B8 47+16 A/B stayed byte-exact
  but regressed from542.939ms /235.754 output tok/s with the cache disabled to
  729.544ms /175.452 tok/s enabled (~25.6% slower). A temporary trace, also
  removed, proved this was not lifecycle churn: each wave imported all144
  recurrent derivatives on the first decode, then the next14 B8 decodes hit all
  144 exact-root entries with zero imports. Keep the independent private-GDN
  alias primitive and the generic derived-state cache, but do not select the
  current private GDN representation for ordinary serving without a materially
  different end-to-end layout/measurement.

### 13 Nov 2026 — prefill root-binding and session-construction hardening checkpoint

- [x] Audited the previously rejected unequal-frontier CUDA prefill extension and
  found the shared first-lane coupling that must be removed before any future
  retry: source-call prefill candidate `StateBinding::prior_tokens` was derived
  from one `bases[0].frontier()` value for every lane. Current production was
  protected by same-frontier admission, so this is not claimed as a serving
  numerical fix. The binding path now takes the common-frontier admission from
  `ResidentBatchRows::frontier()` and derives each lane's state-binding position
  from `ResidentBatchRows::frontiers()`. The existing fail-closed policy remains
  intact: Qwen keeps `unequal_prefill: false`, executor compatibility still
  requires the same prefill base, and ordinary CUDA still rejects mixed-base
  prefill cohorts. No unequal-frontier serving capability is enabled here.
- [x] The CUDA qualification build exposed a real cross-feature regression from
  the newly retained derived-state cache: two direct `ResidentSession` struct
  literals had not acquired the new `derived` field. Centralized session creation
  in `ResidentSession::new` and routed the ordinary allocator, BF16 text candidate
  and native text loader through it, so future resident-session fields cannot be
  omitted by those construction paths.
- [x] Checkpoint gates: formatting/diff checks are clean; the default GPU library
  suite passes 134/134 non-ignored tests (3 ignored); `zerogravity-gpu` compiles
  its `qualification,cuda-cublas` test surface and `zerogravity` compiles the
  `qwen35-cuda-qualification` test surface. Exact physical base0/base64 prefill
  parity is deliberately still pending: l5 does not currently contain the
  approved HF source tree, and `target/models/qwen35-0.8b` is the GGUF fixture
  tree that the existing source preflight intentionally rejects. When the held
  HF source returns, the next phase is: relax the same-frontier guards only in a
  temporary qualification path; prove greedy/max-logit bits plus all42 state
  domains against private singleton execution; then and only then consider
  `unequal_prefill` scheduler/serving admission and measure end-to-end value.

### 13 Nov 2026 — canonical-boundary private B8 GDN recurrent core accepted

- [x] Selected the already-qualified private cached-GDN B8 recurrent core without
  selecting persistent/derived native session state. Canonical F32 recurrent roots
  remain the only checkpoint/rollback/publication authority: all eight lanes still
  import through the exact `StateTransport::RecurrentIn` mapping before the core
  and export through `RecurrentOut` into the ordinary candidate roots before
  Ready/publication. The existing four retained cache slots serve lanes0..3; the
  width-8 cohort arena conditionally admits four additional native recurrent rows
  plus the eight-word private control table only for a direct GDN plan with the
  exact recurrent-state extent. No source/model/session/root/frontier policy enters
  the reusable private primitive, and B4/B2/B1 paths are unchanged.
- [x] B8 decode now executes one retained `CachedDecodePrivateBatch::prepare(8)`
  recurrent core in place across those eight temporary native rows instead of two
  B4 recurrent cores. Gated output deliberately remains the accepted two B4
  launches; canonical state transport remains eight imports + eight exports. The
  complete B8 output is certified once after both gated groups. This is therefore
  materially different from the rejected persistent-derived-state consumer: it
  removes no canonical boundary and retains no native state across tokens.
- [x] Real-model public-runtime feedback used the existing cached
  Qwen3.5-2B snapshot `88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52`,
  B8,47-token prompt,16 outputs, non-LTO/opt1/codegen64 on the l5 RTX3060. Every
  lane produced the same sixteen ID-264 continuation in candidate, signed
  `2f651b7` baseline and reverse-side candidate runs. Warmed candidate samples
  were729.452/723.807ms then702.714/709.535ms after the baseline; baseline was
  759.614/730.590ms. Candidate mean716.377ms versus baseline745.102ms (~3.86%
  lower latency), equivalent to ~178.68 versus171.79 output tok/s (~4.01%
  higher throughput). Treat the magnitude as this controlled short workload, not
  a general performance claim.
- [x] Checkpoint hygiene: production `zerogravity-gpu cuda-cublas` compilation
  passed before measurement; the exact candidate also built successfully through
  the public `zerogravity qwen35-cuda` runner used for the A/B. Formatting and
  diff checks are clean. A broader cold rebuild was intentionally not turned into
  a new qualification campaign at this checkpoint. The temporary `_tmp` runner,
  its patch copy and generated runner artifacts were removed. B16 remains rejected,
  unequal-frontier prefill remains held, and the retained generic derived-state
  cache remains unselected by this path.

### 13 Nov 2026 — ragged private B8 KV transition accepted

- [x] Generalized the retained model-neutral packed-BF16 private KV transition to
  independent B4/B8 causal bases and made only that capability available to the
  ordinary CUDA runtime. It still owns no model/session/root/publication policy:
  caller-authenticated geometry supplies each base, token count, context/slab and
  packed value offset/stride; canonical private BF16 K/V roots remain the only
  checkpoint/rollback/publication state. Every candidate word is written: exact
  committed prefix copy, current append, future-tail zero and appended-BF16
  nonfinite certification. B4 keeps its one-launch path.
- [x] The first explicit B8 single-kernel ABI was rejected before execution:
  32 private K/V root buffers plus activation/status bindings exceeded the existing
  finite CUDA compiler `MAX_BINDINGS=32` contract. The bound was not widened and
  no opaque device-pointer table was introduced. B8 instead uses two reusable
  plane launches (key then value), each with eight private priors, one activation,
  eight candidates and status; per-lane bases/stride/offset stay scalar metadata.
  This preserves the exact ownership/numerical contract while reducing ordinary
  B8 KV transition work from per-lane zero/copy/append launches to two launches.
- [x] Physical RTX3060 qualification is exact with guards/status: legacy B4 cells
  include 0+1/64,7+1/64(+inf),31+8/64,511+1/1024 and960+64/1024; new ragged B4
  bases `[0,17,31,63]` pass; B8 passes ragged
  `[0,1,7,17,31,63,95,127]`, +inf at base7, tokens8/base31 and
  base511/capacity1024. B4 reports one launch and B8 two. The bounded host geometry
  test passes; production `cuda-cublas` check and strict
  `qualification,cuda-cublas` library Clippy pass.
- [x] Ordinary CUDA selects the new transition only for genuine width-8 cached
  decode after independently binding all eight source-call KV descriptors and
  exact BF16 state layouts. B4/B2/B1 and prefill paths are unchanged; the already
  qualified private attention grouping remains separate. Public Qwen3.5-2B ragged
  prompts47..54 with16 outputs, non-LTO/opt1/codegen64, preserved all128 ID-264
  tokens and native width-8 observations. Signed-`60b048d` baseline-first samples
  were716.388/720.154/715.424/715.748ms; candidate samples were
  705.274/715.922/708.475/708.728ms; reverse-side baseline was
  740.553/719.726/720.386/731.080ms. Candidate mean709.600ms versus the two-sided
  baseline mean722.432ms (~1.78% lower latency), or180.39 versus177.20 output
  tok/s (~1.80% higher throughput). This is a controlled short-workload result,
  not a general HTTP/context/vLLM performance claim.

### 13 Nov 2026 — grouped B8 recurrent transport primitive retained; serving consumer rejected

- [x] Retained a model-neutral exact B8 recurrent-state transport primitive in
  the shared CUDA GDN transport layer. One launch transposes eight independently
  authenticated canonical F32 recurrent roots to/from eight native H/V/K planes
  using the same exact U32 source-index mapping and nonfinite status bits as the
  established scalar `StateTransport`. Its ABI is explicit: eight read planes,
  eight write planes and status (17 bindings, below the existing32-binding CUDA
  compiler cap). It owns no model/session/root/frontier/publication authority and
  does not replace canonical roots.
- [x] Extended the existing physical RTX3060 state-transport qualification to
  compare grouped B8 import/export against eight scalar production transports
  and the independent CPU `source_index` oracle. Patterned finite payloads plus a
  lane6 nonfinite payload preserve exact native bytes, exact round-trip canonical
  bytes and identical status `0x0c`; cleanup leaves zero resident bytes/events.
  Production `zerogravity-gpu cuda-cublas` compilation passes.
- [x] Rejected selecting the grouped transport in ordinary B8 serving. The
  candidate replaced eight recurrent imports plus eight exports per GDN site
  with one grouped import plus one grouped export while leaving the accepted B8
  recurrent core/gated/certification/root semantics unchanged. Public
  Qwen3.5-2B ragged prompts47..54 with16 outputs, non-LTO/opt1/codegen64, kept
  every generated ID at264 and every observed native cohort at width8. Signed
  `775dfa6` baseline-first samples were688.765/692.501/687.755/693.720ms
  (mean690.685ms); candidate was692.630/689.677/691.798/690.313ms
  (mean691.105ms); reverse-side baseline was701.500/688.477/690.255/699.197ms
  (mean694.857ms). The two-sided baseline mean692.771ms versus candidate691.105ms
  is only ~0.24% lower latency/~0.24% higher throughput, while candidate was
  slightly slower than the first baseline side. That is noise-level for this
  workload, so the ordinary consumer was removed. Keep the independently useful
  primitive; do not retry this same serving selection without a materially
  different composition or measurement.

### 13 Nov 2026 — packed-BF16 batch greedy retained; B8 serving selection rejected

- [x] Re-profiled the current warm Qwen3.5-2B ragged B8 cached-decode path after
  the accepted B8 recurrent-core and KV changes. Complete device traversal is
  now roughly27.7--28.1ms/token. Projections dominate at about15.5--15.8ms:
  output head ~3.35ms, 24x12288x2048 LaneStrided ~4.6ms,
  24x2048x6144 RoundedSegments ~3.0ms, 18x8192x2048 Ordered ~2.35ms,
  with the remaining projection families smaller. Recurrent remains ~6ms;
  B8 KV is now ~1.3--1.4ms versus the older ~2.85ms, confirming the accepted
  private KV transition moved that region materially. Temporary device-event
  probes were removed.
- [x] Extended the shared native batch-greedy reducer with an exact packed-BF16
  numeric-zero mode for bounded 2/4/8-row geometry. The first stage reads
  row-major packed BF16 directly, widens the selected max bits exactly, preserves
  signed-zero numeric ties and BF16 subnormal order, and carries the same
  numeric-zero comparison through partial reductions. Existing F32 batch greedy
  and single-row BF16 greedy paths are unchanged; the primitive owns no
  model/root/publication policy.
- [x] Physical RTX3060 B8 qualification passes against an independent host
  numeric-zero oracle with repeated maxima, -0/+0 ties and positive BF16
  subnormals. Exact token/max/status packets match; the 512-token fixture uses
  three native reduction dispatches plus eight packet transports and leaves zero
  resident bytes/events after readback cleanup.
- [x] Rejected selecting transient batch-BF16 greedy in ordinary B8 serving.
  Public Qwen3.5-2B ragged prompts47..54 with16 outputs preserved every ID264
  and native width8. Signed `c12acab` baseline samples were
  686.935/683.515/683.572/685.292ms (mean684.829ms); candidate samples were
  687.189/679.726/684.235/676.050ms (mean681.800ms), only ~0.44% lower latency.
  Two reverse-side baseline attempts were interrupted before model startup and
  provide no evidence. The gain is too small to accept without a clean bracket,
  so the serving consumer and its transient scratch allocation were removed.
  Keep the independently qualified primitive for future composition, especially
  a materially different head-to-greedy path.

### 13 Nov 2026 — exact B8 head-to-greedy partial primitive retained; serving fusion rejected

- [x] Built a reusable CUDA head-to-greedy partial primitive at the shared BF16
  GEMM layer. It preserves the accepted B8 inner-major
  `LaneStrided<16,512>` per-logit arithmetic and BF16 round-to-nearest exactly,
  then emits row-major three-word `[token,max_bits,flags]` greedy records rather
  than requiring a complete BF16 vocabulary tensor. Numeric-zero ordering,
  lowest-ID ties, BF16 subnormal ordering and the existing nonfinite status bit
  are explicit. The companion shared batch-greedy continuation reduces arbitrary
  exact partial records to the existing private packets. Neither primitive owns
  model/source/session/root/publication policy.
- [x] Physical RTX3060 qualification compares the retained partial path against
  the accepted full B8 inner-major BF16 head followed by packed-BF16 batch greedy.
  Final token/max/status packets match byte-for-byte for both finite patterned
  operands and an injected-nonfinite case. The final retained physical geometry
  preserves the original head CTA parallelism: each 128-thread CTA computes the
  same eight vocabulary columns as the accepted head, reduces those eight
  already-computed BF16 values to one record per row using 768B static shared
  scratch, and writes one record/row/CTA. The primitive remains geometry-derived
  and is not selected by ordinary serving.
- [x] Rejected three serving compositions on the same public Qwen3.5-2B ragged
  B8 prompts47..54,16 outputs, non-LTO/opt1/codegen64 workload. Signed
  `85f458f` baseline samples were
  680.971/686.813/678.765/678.938ms (mean681.372ms), with every generated ID264
  and native cohort width8. A 32-column-per-group serial head was
  725.202/736.571/761.847/742.572ms (mean741.548ms, ~8.8% slower). An
  8-column-per-group serial head was
  701.286/699.647/701.111/702.707ms (mean701.188ms, ~2.9% slower). The
  CTA-preserving design was
  683.249/675.755/683.421/686.327ms (mean682.188ms), ~0.12% slower/noise.
  All variants retained exact packet/ID behavior. Ordinary decode therefore
  remains on the full BF16 head plus existing greedy path; all selector/plumbing
  changes and transient serving allocations were removed. Keep the exact shared
  primitives for other compositions/models, but do not retry these same tilings
  without a materially different architecture.

### 14 Nov 2026 — grouped ConvB4 state transport retained; serving consumer rejected

- [x] Added a model-neutral exact ConvB4 state-transport primitive at the shared
  CUDA GDN state layer. One launch batches four independently authenticated
  canonical ConvIn or ConvOut roots with explicit bindings (four sources, four
  destinations, one status), preserving the scalar canonical
  F32[channel,frame] <-> native BF16[frame,channel] mapping, exact BF16-widening
  requirement and existing ConvIn/ConvOut status bits. It owns no cache-slot,
  model, session, root, frontier or publication policy.
- [x] Extended the existing RTX3060 state-transport qualifier. Four patterned
  convolution roots, including an infinity payload, compare grouped ConvIn/Out
  against four scalar production transports plus the CPU source-index oracle.
  Native BF16 bytes, round-trip canonical F32 bytes and combined status 0x03
  match exactly; the full state-transport qualifier still retires with zero
  resident bytes/events.
- [x] Rejected selecting grouped ConvB4 transport in ordinary B8 serving. The
  candidate changed only each existing B4 convolution group from four scalar
  imports + unchanged B4 conv core + unchanged row split + four scalar exports
  to one grouped import + the same core/split + one grouped export, reducing a
  B8 convolution stage from20 launches to8 without changing cache/state math.
  Because cross-process GPU timing was unstable, the final decision used one
  binary/one loaded model with a temporary runtime selector and same-process
  ABBA waves on public Qwen3.5-2B ragged prompts47..54,16 outputs. Every token
  remained ID264 and native cohort width8. Baseline samples were
  692.766/693.022/683.367/686.523ms (mean688.920ms); grouped samples were
  696.666/687.608/686.689/685.816ms (mean689.195ms), ~0.04% slower/noise.
  The temporary selector and serving consumer were removed. Keep the exact
  shared primitive for other compositions/models; do not select this same
  ordinary consumer without materially different evidence.

### 14 Nov 2026 — dual Q/K head-RMS primitive retained; serving fusion rejected

- [x] Added a private model-neutral ordinary-text primitive that composes the
  already-selected query-head and key-head RMS operations into one physical
  launch. Each CUDA block still owns exactly one256-wide Q or K head and uses
  the identical existing square-sum reduction tree, epsilon addition, rsqrt,
  raw-gamma multiply, BF16 rounding and nonfinite status semantics. The ABI is
  explicit: one packed-attention input, independent Q/K gamma inputs, independent
  Q/K outputs and shared status. No public PlanPrimitive/PrimitiveKind, model,
  session, root, position or publication policy was added.
- [x] Extended the existing physical stateless-Q/K RMS qualifier rather than
  adding a token-only proxy. On RTX3060 the original ragged causal path, the
  retained wide two-launch stateless Q+K path and the new one-launch dual path
  all match query bytes, key bytes, inactive bounded tails and status bit-for-bit
  over lane rows47..54 (404 active rows in a513-row bounded ABI). The existing
  injected BF16 +inf query-gamma fixture reports status2 identically
  (`STATELESS_QK_RMS_PASS ... dual=true exact=true status=2`).
- [x] Rejected selecting the dual primitive in current ordinary B8 serving.
  Final evidence used one binary and one loaded public Qwen3.5-2B model with a
  temporary runtime selector and same-process ABBA waves on ragged prompts47..54,
  16 output tokens. Every lane retained sixteen ID264 tokens and native width8.
  Baseline samples were691.784/694.114/688.952/693.164ms
  (mean692.004ms); dual-Q/K samples were
  689.787/696.268/693.418/696.194ms (mean693.917ms), about0.28% slower.
  The temporary selector and serving integration were removed. Retain the exact
  shared primitive for another graph/model where eliminating the launch boundary
  has material value; do not select this same consumer without new evidence.

### 14 Nov 2026 — certified recurrent export retained; serving composition rejected

- [x] Added a reusable shared GDN transport primitive that composes exact
  RecurrentOut canonical-state export with finiteness certification of one
  final 2,048-element BF16 GDN output row. The recurrent H/V/K -> canonical
  H/K/V U32 transpose and its status bit8 are unchanged; the first2,048 export
  threads additionally inspect the independent BF16 certificate payload and OR
  only the existing final-output nonfinite bit2. The ABI remains explicit
  (recurrent source, canonical destination, read-only certificate, status) and
  owns no model/session/root/frontier/publication policy.
- [x] Extended the existing physical RTX3060 state-transport qualifier. A finite
  recurrent row plus finite certificate matches scalar RecurrentOut bytes and
  leaves status0. The existing lane6 recurrent +inf fixture plus an injected BF16
  +inf certificate matches the scalar canonical export exactly and reports
  0x0a (= recurrent-out bit8 | final-output bit2). The complete qualifier still
  retires with zero resident bytes/events. Test compilation was also checked
  separately with cargo check --tests; the heavy debug test link required only
  disabling test debuginfo to avoid an environment/linker kill, not a code change.
- [x] Rejected selecting the fused export/certificate path in ordinary B8
  serving. The candidate replaced one whole-B8 gated-output certificate plus
  eight normal recurrent exports with eight certified exports, leaving the two
  accepted B4 gated kernels, canonical roots, recurrent arithmetic and
  publication ordering unchanged. Same-binary/one-model ABBA on public
  Qwen3.5-2B ragged prompts47..54 with16 outputs preserved every ID264 and
  native width8. Baseline samples were
  675.811/680.222/677.530/682.926ms (mean679.122ms); fused samples were
  678.941/679.050/683.398/684.030ms (mean681.355ms), ~0.33% slower.
  The temporary selector and serving integration were removed. Keep the exact
  primitive for another graph where certification can amortize differently; do
  not select this same ordinary consumer without materially different evidence.

### 14 Nov 2026 — B8 private-KV CTA256 accepted

- [x] Revisited the remaining state-boundary cost without weakening canonical
  roots. Direct canonical-state execution inside the retained private recurrent
  core was not implemented: its frozen PTX gets its memory behavior from
  contiguous native H/V/K vector loads/stores, while canonical H/K/V transposes
  the final 128x128 axes and would turn those accesses into gathers/scatters.
  Likewise, pooled candidate-root backing is intentionally checked out as fresh
  uninitialized logical storage and retains no prior RootBinding/frontier
  provenance, so incremental KV patching would require a new state-cache
  authority rather than a local kernel optimization.
- [x] Tuned only the physical CTA width of the already-accepted model-neutral B8
  packed-BF16 private KV plane kernel. Every thread still owns exactly one U32
  (two BF16 values) with the same prefix-copy/current-append/future-zero branch,
  input addressing, nonfinite check and candidate write. B4 remains at32
  threads; B8 now uses256 threads, reducing block count8x without changing the
  two-plane ABI, binding cap, root semantics or arithmetic.
- [x] Physical RTX3060 qualification passed unchanged at B8 widths32/64/128/256
  across the complete guarded matrix: ragged bases [0,1,7,17,31,63,95,127],
  injected +inf/status2, tokens8/base31 and base511/capacity1024 all remained
  bit/guard/status exact. Same-binary/one-model forward/reverse serving sweeps on
  public Qwen3.5-2B ragged prompts47..54 with16 outputs preserved every ID264
  and native width8. Four measured samples per width averaged:32=687.760ms,
  64=678.130ms,128=678.374ms and256=675.905ms. CTA256 was also the most stable
  (675.148--676.997ms), about1.72% lower latency /1.75% higher throughput than
  CTA32. Retain CTA256 as the generic B8 private-KV geometry; no model selector
  or new primitive was added.

### 14 Nov 2026 — post-CTA256 profile refreshed; recurrent-CTA and Rounded-pair variants rejected

- [x] Re-profiled the current signed B8 CUDA path after the accepted private-KV
  CTA256 change using temporary per-GEMM device events, then removed the probe.
  The probe resolved each event immediately, so these numbers are for relative
  kernel ranking only, not end-to-end throughput. The repeated decode families
  remain concentrated in the same places: 24x12288x2048
  LaneStrided<16,512> inner-major =5252.096us total /218.837us mean;
  24x2048x6144 RoundedSegments<2048> =3336.128/139.005us;
  18x8192x2048 Ordered =2639.872/146.660us;
  24x2048x2048 LaneStrided<16,256> =1148.160/47.840us;
  18x32x2048 LaneBlocked<32,64> =1124.352/62.464us; and
  6x5120x2048 LaneStrided<16,512> =682.080/113.680us. Two observed
  248320-head launches (prefill terminal + cached decode) measured7068.768us
  total. CTA256 KV therefore did not change the dense-projection priority map.
- [x] Rejected changing only scalar recurrent StateTransport CTA width. Exact
  RecurrentIn/RecurrentOut index equations and status semantics passed the full
  physical state-transport qualifier at128/256/512 threads, but same-process
  public Qwen3.5-2B B8 forward/reverse waves were not stable or positive:
  128-thread samples were733.083/699.858/693.904/703.012ms;
  256-thread samples859.339/699.015/693.199/704.745ms; and512-thread samples
  707.643/709.477/699.956/694.774ms. The 256-thread path showed a severe stall
  and order effects crossed for512. Restore/keep the exact128-thread transport;
  do not add a width selector for this path.
- [x] Rejected paired BF16 segment-boundary conversion in the B8 K64 Rounded
  kernel. A temporary SM86 candidate replaced four scalar cvt.rn.bf16.f32
  conversions at each RoundedSegments boundary with two
  cvt.rn.bf16x2.f32 conversions, then widened the exact packed BF16 bits and
  accumulated them in the original scalar order. It changed no MMA, K64 stage,
  segment boundary or output rounding. The focused hot-shape RTX3060 qualifier
  at M256/N8/K6144/terms2048 matched the accepted scalar kernel output/status
  bit-for-bit; earlier broad synthetic cases also matched until that intentionally
  large suite hit the cumulative PTX budget. Two same-process real-model device
  profile waves were flat: accepted48-call aggregate6049.312us /126.027us mean
  versus paired6042.144us /125.878us mean (~0.12%). Candidate entries, selector,
  qualifier, profiler and runners were removed. Keep the accepted Rounded K64
  kernel and pursue a materially different bottleneck rather than this conversion.


### 14 Nov 2026 — LaneBlocked64 row sharing and K64 weight-cache hints rejected

- [x] Evaluated the real 18x 32x2048 LaneBlocked<32,64> decode family rather
  than extending the already-rejected LaneBlocked inner-major path. The current
  B2/B4/B8 shared-weight specialization only covers terms=32; terms=64
  therefore falls back to the generic per-row kernel. A temporary generic
  lane_blocked_rows_fixed<ROWS,TERMS> candidate added exact B2/B4/B8
  terms=64 entries, sharing each weight load across independent physical rows
  while preserving every row's original contiguous64-term accumulation and the
  same32-lane halving reduction tree. The existing physical independent-row
  qualifier passed B2/B4/B8 at K2048 against the accepted B1
  LaneBlocked<32,64> kernel exactly.
- [x] Rejected selecting that terms64 shared-weight specialization. Same-binary
  public Qwen3.5-2B B8 ABBA on ragged prompts47..54 with16 outputs preserved
  every ID264/native width8 and initially looked modestly positive: baseline
  715.561/700.660/692.570/695.971ms (mean701.191ms) versus candidate
  693.613/696.617/697.776/695.979ms (mean695.996ms), ~0.74% lower latency.
  Direct alternating device timing of the exact production-certified
  32x8x2048 LaneBlocked<32,64> kernel showed the opposite and is the stronger
  primitive evidence: accepted mean96.252us / median93.184us
  (91.863us mean after the first-pass outlier), candidate mean107.904us /
  median108.032us (107.520us after first pass). The whole-model difference was
  therefore order/thermal noise. Candidate entries, selector, qualifier
  extension, timing harness and runner were removed; retain the existing generic
  terms64 path.
- [x] Evaluated weight-only cp.async.cg.shared.global cache policy for the two
  hot B8 K64 tensor-core families while leaving activation copies on
  cp.async.ca, shared-memory layout, MMA sequence, reduction and rounding
  unchanged. Separate candidate entries for 8192x8x2048 Ordered and
  2048x8x6144 RoundedSegments<2048> matched accepted output/status exactly on
  patterned operands at the real hot shapes.
- [x] Rejected the .cg candidates after two alternating device-timing repeats.
  Ordered was consistently worse after removing each repeat's first-pass
  outlier: accepted/candidate211.383/214.016us in repeat1 and
  181.979/184.174us in repeat2 (~1.25%/~1.21% slower candidate). Rounded was
  not stable: repeat1 favored .cg196.901/193.682us (~1.63%), while repeat2
  reversed to221.029/222.048us (~0.46% slower). Do not add cache-policy
  selectors for this noise-level/non-general effect. All candidate helpers,
  entries, selectors and timing code were removed; production remains byte-for-
  byte on the accepted .ca K64 path.

### `c282f20` — HIP source-profile compilation restored

- [x] Fixed a real HIP-only cross-feature regression: the model-neutral packed-BF16
  numeric-zero batch-greedy kernel had been incorrectly hidden behind the
  `cuda-cublas` feature even though HIP source execution also compiles and uses the
  shared primitive. The kernel is again available independently of CUDA without
  changing its arithmetic, ABI or selected CUDA serving consumer.
- [x] Updated stale HIP-facing test/support `QwenHipProfile` literals to state the
  existing singleton physical policy explicitly as `native_rows: 0`; no native
  HIP batching capability is granted by this repair.
- [x] X2 compile/link validation passed for `zerogravity-gpu` with `hip-source`,
  `qwen_hip_sdk` and `fabric_sdk` with `qwen35-hip,serve`, and a temporary release
  27B SDK/HTTP diagnostic. The actual 27B diagnostic was externally terminated
  during model load without a Rust panic/error; VRAM returned to baseline and no
  KFD client remained. A later tiny HIP smoke was terminated during compilation
  before physical execution.

### 14 Nov 2026 — X2 tiny physical HIP health re-established

- [x] Synced X2 to exact l5 `2caf304` without push transport, then built a
  temporary self-validating HIP C++ kernel with the installed CLR 7.2.4 toolchain
  and the exact ROCm device-library store referenced by that CLR. Physical
  execution ran only through `python3 -B scripts/native-gpu.py -- ...` and exited
  0 on AMD Radeon 8060S / `gfx1151`: device count1, 256 exact `i*17+5` words,
  checksum `556160`.
- [x] Post-run state returned to the exact pre-run baseline:
  `272351232/103079215104` VRAM bytes, busy0, no KFD client, no Cargo/model
  process, and dotlink cgroup `oom=0`/`oom_kill=0`. The temporary smoke source,
  binary and all transfer bundles were removed.
- [x] The earlier external termination is now localized away from HIP runtime
  health. Focused Rust test builds could still disappear without an exit code
  both inside and outside `native-gpu.py`; a plain `hip` unit-test build
  completed and linked in about2m15s, and no cgroup/kernel/systemd-oomd OOM
  evidence was observed. A temporary test-gate source experiment was fully
  discarded, so no runtime/source implementation change survives from this
  diagnostic work.
### `134a571` — HIP qualification boundary repaired; 27B host-load blocker localized

- [x] Fixed another real HIP-only cross-feature regression exposed by the tracked
  27B context preflight: broad `qualification` unconditionally called the retained
  CUDA-only private-BF16 KV qualifier. The generic batch-KV qualifier remains
  available; the private BF16 physical qualifier is now called only with its actual
  `cuda-cublas` implementation feature. L5 exact HIP-qualification `cargo check`
  passes after a warmed retry; X2 release `qwen_source_contexts_hip` builds on the
  exact signed commit.
- [x] X2 host-only canonical 27B `cache-preflight` passes on snapshot
  `98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e`:
  exact source remains unchanged; 512/1K/2K capacity cells complete without GPU
  access, while the existing >=4K refusals remain capacity results. This excludes
  the source archive/cache-plan path as the current external-kill boundary.
- [x] Historical HTTP504 is not evidence against the signed resident route: R9/R10
  ran on 5 Nov, while explicit75GiB resident-budget plumbing landed 8 Nov in
  `d16f096`. The historical streamed27B C1 path was ~240s/request, above the
  unchanged180s HTTP deadline; the later resident C1 path was ~5.5s/request.
- [x] A current-main diagnostic using the exact 27B snapshot, explicit75GiB budget
  and unchanged180s server contract linked after one warmed release retry, but was
  externally terminated ~53s into model load before any HIP allocation: VRAM stayed
  at `272351232` bytes/busy0, with no Rust error and cgroup OOM counters all zero.
  Therefore no new HTTP result follows.
- [x] The narrower in-tree host-only canonical runtime source/tokenizer test was
  also externally terminated twice (no exit code/error, no GPU), while the separate
  exact source/cache context preflight passes. The current blocker is therefore
  localized to the runtime `open_source` path (canonical `qwen35_source::open`
  and/or authenticated tokenizer construction/retention), before
  `ResidentModel::load_ordinary_cpu_source_with_budget` and before HIP allocation.
- [x] Isolated tokenizer construction independently from source opening. The exact
  canonical27B `tokenizer.json` is 12,809,320 bytes with SHA256
  `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`;
  the existing release tokenizer test passes construction, serving-inventory
  verification, encode/decode and bounded-prefix operations in0.71s. Tokenizer
  construction/retention is not the blocker.
- [x] A smaller host-only real-source probe also completed the complete canonical
  27B Qwen binding chain when isolated from the full runtime binary: exact18 shard
  authentication,55,563,006,776 source bytes,1,199 tensors,851 text/348 other
  roles,64 layers/states, ordinary CPU-source seal and a1K plan with64
  boundaries/112 domains. This excludes deterministic Qwen role/binding/plan
  construction as the blocker.
- [x] Found and fixed one concrete shared cache inefficiency in signed `b0cf0b2`:
  ordinary Qwen runtime previously called fully verifying `open_snapshot`, hashing
  all31 snapshot payloads (55,586,113,293 bytes), then
  `VerifiedWindowPlan::open` independently re-authenticated every exact shard.
  New `SnapshotDescriptorLease` authenticates the snapshot manifest and pins exact
  read-only descriptors/lengths without claiming payload verification; ordinary
  Qwen then performs its existing SHA checks on every consumed metadata payload
  and the authoritative whole-shard `ExtentSource::scan_verified` exactly once.
  Normal `SnapshotLease/open_snapshot` semantics are unchanged for every other
  consumer.
- [x] Added a mutation boundary test: a same-length modified payload may be bound by
  the explicitly non-authoritative descriptor lease, while both normal verified
  snapshot opening and downstream `SourceWeights` authentication reject it.
  All8 cache/source-bridge tests pass; strict artifacts+cache Clippy passes; HIP
  and CUDA Qwen production feature checks pass. Global strict HIP/CUDA Clippy is
  still stopped by pre-existing unrelated dead-code/too-many-arguments warnings.
- [x] Exact X2 candidate source binding completes with the redundant cache-wide hash
  removed. A baseline full-double-verification probe took92.82s and a warmed
  descriptor candidate took57.24s, but this is cache/order-sensitive diagnostic
  timing, **not** a controlled performance claim. The structural claim is only one
  complete snapshot payload hash removed while exact source authentication remains.
- [x] Closed the apparent full-runtime host-load blocker without changing source.
  Release thin-LTO test links and silent long-running X2 jobs had been conflated with
  runtime failure. A warmed optimized test-profile build
  (`opt-level=3`,debug0,16 codegen units) produced the full runtime unit-test
  binary; running that exact binary under a wrapper that emitted only an external
  2s progress heartbeat let the unchanged canonical host test complete in75.20s.
  RSS stayed about16..37MiB while the same authoritative shard scan ran. It printed
  `SOURCE_SDK_CANONICAL_HOST_PASS ... source_plan=true tokenizer=true
  final_reader=true gpu=false` and exited0. The heartbeat is connector execution
  plumbing only; it is not a ZeroGravity runtime requirement. Do not describe the
  prior silent termination as a Qwen/source correctness bug.
- [x] After host closure, attempted one reference-free **liveness-only** 27B public
  HTTP diagnostic with exact snapshot, explicit75GiB `QwenHipWithBudget`,
  active1/context1K/output3, an exact synthesized47-token raw prompt and the
  unchanged serving180s response deadline. It ran only through
  `scripts/native-gpu.py` with guarded private-loopback setup and an external5s
  heartbeat. No numerical/reference acceptance was claimed because the approved
  66-call material remains absent.
- [x] That physical diagnostic reached real HIP allocation before any HTTP result:
  VRAM rose from the clean ~272MiB baseline to ~31.376GB and GPU busy reached6%.
  Despite the heartbeat the complete isolated process disappeared about10..12s
  after model-load start with no Rust panic/error, no cgroup/kernel/systemd-oomd OOM
  evidence and no AMDGPU/KFD reset/fault log. Therefore **no HTTP status or serving
  liveness result follows**.
- [x] Corrected the earlier ownership observation: X2 shell `/proc` is inside
  Bubblewrap's private PID namespace, so it could not prove host-global process
  absence. Host-global KFD sysfs does expose the retained owner. Exactly one entry
  exists at `/sys/class/kfd/kfd/proc/2406838`; it owns31,098,232,832 bytes of
  VRAM, six KFD queues, reports `pasid=0`, zero CU occupancy, zero faults,
  `page_in=23470`, `page_out=0`, and remained byte-for-byte stable across the
  observation window. Total device VRAM was31,375,888,384 bytes at the same
  checkpoint, leaving only ~278MiB outside that owner—approximately the normal
  baseline. Do not call the excess anonymous driver accounting.
- [x] The dotlink hardware capability is not that KFD owner. Device mount sources
  are pinned with Linux `O_PATH|O_NOFOLLOW|O_CLOEXEC` and passed to Bubblewrap
  via `--dev-bind`; their fdinfo has no DRM client/memory accounting. A matched
  non-GPU control using the same durable Job → Bubblewrap → `nix develop` →
  `native-gpu.py` → nested-unshare chain ran for35s with5s progress ticks and
  exited0. The earlier10..12s tree loss is therefore not a generic job/native-gpu
  timeout or parent-lifetime failure.
- [x] The explicit75GiB budget selects **resident** storage for the canonical27B
  ~53.8GB source-weight extent. Preparation allocates/uploads resident projection
  operands sequentially before source-page/parameter/workspace completion. The
  ~31GB KFD owner therefore localizes the failed physical attempt to a partial
  resident-weight upload/allocation phase, still before HTTP serving. No
  ZeroGravity lease/drop defect is established: the whole userspace tree was lost
  abnormally, so ordinary Rust teardown could not run.
- [ ] X2 remains physically dirty and the blocker is now the host KFD/process-
  lifetime cleanup boundary represented by owner `2406838`, not source opening,
  HTTP, or generic dotlink execution. Do not launch another27B **or ROCm2B** while
  that owner/VRAM remains. Do not implicitly reset the GPU, restart dotlink, kill
  an unseen host process, or force KFD reclamation. Running kernel is7.3.1 while
  the current-system kernel path points at7.3.3; that is an observation only, not
  evidence that a reboot/update fixes this incident. Any operator-level recovery
  should be explicit before model work resumes. Accepted66-call and populated1K/2K
  references remain absent; never fabricate/repin them.

### 14 Nov 2026 — shared-input B8 projection-pair primitive retained; consumer rejected

- [x] Added one model-neutral B8 shared-input projection primitive that composes
  an exact Ordered K64 projection with an independent LaneBlocked<32,T>
  projection under one launch while preserving both original reduction orders,
  row-major activation semantics, separate outputs/status and no
  model/source/session/root/publication authority. The secondary remains one row
  per CTA, so this does not resurrect the rejected LaneBlocked64 row-sharing
  specialization. Physical RTX3060 qualification matches both accepted GEMMs
  byte-for-byte with zero status.
- [x] Direct alternating timing at the real2B hot shape
  8192x8x2048 + 32x8x2048 measured separate accepted launches at
  168.230us mean versus155.752us for the composed primitive (~7.42% lower).
  Keep the reusable primitive and focused exactness test.
- [x] Completed the previously missing loaded-model ordinary-Qwen A/B on l5.
  The structural candidate composed only adjacent all-active B8 projections that
  share the exact SSA input, with primary Ordered arithmetic, secondary
  LaneBlocked<32,T>, equal inner dimension and both resident weight owners. The
  Qwen ordinary builder emits exactly this `Qkvz(normal)` then `Ba(normal)` pair
  before their first consumer, so the candidate reordered no dependency/root/state.
  Public runtime used canonical cached Qwen3.5-2B, `native_rows=8`, ragged raw
  prompts47..54,16 output tokens each, non-LTO/opt1/codegen64. Every completed run
  preserved all128 generated IDs at264 and every GPU observation at native width8.
- [x] Reject the ordinary-Qwen consumer. Same candidate-capable binary, selector
  off/on with external progress heartbeat only around the process: first baseline
  warmed samples667.525/664.964/664.582ms (mean665.690); candidate
  709.155/697.990/698.606ms (mean701.917); reverse baseline
  719.367/711.407/736.857ms (mean722.543); reverse candidate
  670.788/674.105/670.751ms (mean671.881). Two-sided means are baseline694.117ms
  versus candidate686.899ms (~1.04% lower latency/~1.05% higher output throughput),
  but the sign flips by order and side-to-side drift is far larger than the net
  effect. This fails the repeatability bar; do not select it on that average.
  Temporary consumer/selector/runner/include view were removed. Clean production
  `zerogravity-gpu --features cuda-cublas` compilation passes and RTX3060 returned
  to41MiB baseline. The accepted ordinary CUDA path is unchanged.
