# ZeroGravity — current handoff

Updated: 2 January 2027 (Singapore). **Stage 3a/3b — compare the
[40 Qwen combinations](../plans/model-execution/TODO.md#qwen-execution-matrix)
against matched upstreams.** The selected implementations passed scoped
checks; no blanket performance acceptance. Stages 1 and 2 are accepted in scope.

**[27B GGUF Q4 and Q8 on CPU and ROCm](../plans/model-execution/TODO.md#execution-foundations).**
X2: Unsloth UD-Q4_K_M and Q8_0 used verified windows at 4 GiB host.
On gfx1151, all 248,320 logits and 112 domains matched CPU ReferenceV1
through split prefill and decode replay. [Cached `run` and `serve`](../plans/serving-and-speculation/TODO.md#serving-and-speculation)
returned ` Paris.` (5 + 2) on both files and backends. On that prompt,
both CPU runs matched every llama.cpp Haswell logit at both decisions.
CPU matched on 65+2 too (30+30+5 versus one Haswell prompt batch).
[Exclusive CPU](CURRENT_BASELINE.md#qwen38-27b-cpu) now retains admitted
projections and can scan 512 prompt positions together. Q4 513+2 and
Q8 65+2 matched Haswell. Q4 2,063+32 dropped from 1,297 to 321 s,
still slower than llama.cpp. [Grouped HIP experts](CURRENT_BASELINE.md#qwen4-35b-a3b-rocm)
and [input-first grids](CURRENT_BASELINE.md#qwen38-27b-rocm) also helped
at 1K/2K, not enough to close the gap.
Both backends served overlapping requests, queued a third, rejected
overload and isolated a stream disconnect. At 4 GiB Q4 admitted two CPU
requests with 8K slots. With 16K slots both files admitted one, refused
the second and recovered. These are reservations. Q4 CPU completed
211+2 and 37+8 separately. ROCm stages the source in
windows but requires full device residency. Packed decode paired rows
in mixed arrivals including Q4 1,028+64 or Q8 257+4 (`stop`); Q8 also
delivered identical 231+32 alone and under queue and disconnect pressure.
No general long-context claim.

**[27B GGUF Q1/Q2 on CPU and ROCm](../plans/model-execution/TODO.md#execution-foundations).**
X2 served Unsloth UD-IQ1_M and UD-IQ2_XXS at 512-position capacity.
Both backends passed `run` using a 9,728 MiB host budget. Short HTTP
completions agreed with CPU `run` and same-file llama.cpp. CPU also
matched all llama.cpp logits on 5+2 and through the stop decision on a
19-token instruction. With grouped recurrence and original-byte gathers,
gfx1151 matched CPU ReferenceV1
on all 248,320 logits and 112 domains through
split prefill and restore/replay. At 2,048 capacity both files on both
backends passed queue pressure and a disconnect, then matched isolation
for the 65+2 CPU or 257+2 ROCm peer and 5+2 queued request.
[Next work](#7-continuing-from-another-session).

**[Published one-bit GGUF](../plans/model-execution/TODO.md#execution-foundations).**
X2 CPU and gfx1151 ran both sizes of Majipa Q1_0 and IQ1_M, including
2B merged GDN weights. Bitwise ReferenceV1 logits and state on 0.8B
Q1_0 through 16,640, the other three at 260/512. Both IQ1_M files
and 2B Q1_0 also served 16,389+32 on engineering prose. [Ordinary serving](../plans/serving-and-speculation/TODO.md#serving-and-speculation):
16,389 + 8 on 0.8B Q1_0, 37 + 513 on Q8_0 (also `run` on CPU and ROCm). No one-bit file
followed the short instruction. 0.8B IQ1_M text differed on CPU and
ROCm. All four CPU runs reproduced every llama.cpp Haswell logit for
eight decisions on that exact 19-token instruction. The differing ROCm
reply matched CPU ReferenceV1 bit for bit on every logit; public CPU
uses GGML prompt reductions and Log1p.

**[Published mixed GGUF](../plans/model-execution/TODO.md#execution-foundations).**
X2 CPU and gfx1151: ordinary short requests matched for 0.8B and 2B
UD-IQ2_XXS and UD-Q2_K_XL, plus 2B Q4_K_M and Q8_0. Direct logits and
state matched at 260/512. The Q5_K gather uses the same source as the
output head. [Answers varied](../plans/serving-and-speculation/TODO.md#serving-and-speculation);
0.8B IQ2_XXS exhausted eight tokens without answering. CPU reproduced
all eight full Haswell logit vectors. Both sizes of UD-Q2_K_XL, 2B
UD-IQ2_XXS and 2B Q4_K_M also matched through stop on the same 19-token
instruction. No general quality claim.

**[Indexed CPU BF16](../plans/model-execution/TODO.md#execution-foundations).**
X2 0.8B and 2B: 8/4-row causal windows matched serial logits and all 42
state domains. Both completed raw SDK and HTTP requests, with pressure,
cancellation and retry. With resident weights, both shared FFN and head
projections across unequal decode histories. Each row matched all isolated
logits and domains. Both served 1,028+64 alongside shorter peers and
8,193+32 alone at 6 GiB. The same worker streamed 27B at 4 GiB:
5 + 2 SDK with Torch projections, 17 + 2 HTTP with mixed Torch and
two full state-only prompt windows.
Mixed Torch also served 8+2 and queued 5+2 during cancellation and
429 overload. Only the mixed profile matched
independent HF logits and state: two teacher-forced and three greedy
positions (AVX2 including oneDNN). On the same greedy trajectory,
a four-row prompt followed by one decode matched all logits and state
at four and five. An 18-position extension matched all 128 state
components at 8, 16, 17 and 18 and both readouts at 17 and 18. The
product uses that profile for 27B.

**[Ordinary GGUF at 8K and 16K+](../plans/serving-and-speculation/TODO.md#serving-and-speculation).**
X2 CPU, 6 GiB host: all six files per size served 16,389 actual inputs.
0.8B Q4_K_M and Q8_0 generated 128 tokens, the others 32. Tiled IQ1
folds its shift into integer eighths. Rechecked 2B IQ1_M against all
Haswell logits on eight short decisions. Not a quality claim.
X2 gfx1151: original 0.8B Q8_0/Q4_K_M served 4,088 + 8 and matched
CPU ReferenceV1 state and logits in separate 4,096-position tests.
All 24 unscaled packed dots passed prefill and decode. All six selected
GGUFs per size served 8K and 16K+ on gfx1151. On engineering prose
Q8_0 served 16,389+128 at 0.8B and 16,389+8 at 2B. Both sizes of both
Q2 mixes served 16,389+32. On the same text Q4_K_M
served 16,389 + 256 at 0.8B and 8,193 + 103 and 16,389 + 86 (natural
stops) at 2B. Both 0.8B Q8_0 and 2B Q4_K_M passed 37 + 513 via `run`
on CPU and gfx1151. These results do not extend full-state evidence.

**Private FP8 CPU delivery is complete in the requested L5 scope.**
[Fresh 8K GDN](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#fresh-8k-gdn-comparison)
and [genuine 2B NVFP4](#scaled-gguf) passed direct CPU comparisons.
Private NVFP4 SDK delivery matched Haswell text through 16K on X2.
The published F8_E4M3 tensor export matched GGML on A1 CPU. No model
route. The lost teacher stream is no longer a prerequisite.
[Resume here](#7-continuing-from-another-session).

[Private FP8 CPU](#dynamic-fp8-cpu):
The worker delivered 2,496 + 64 at 1.5 GiB and [8,128 + 64 in
155.45 s](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-qkv-and-eight-position-attention--26-dec)
at 2 GiB. [Two concurrent 2K requests](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#concurrent-2k-delivery--26-dec)
matched isolation at 2 GiB. The [4K repetition check](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#raw-4k-repetition--26-dec)
found different first choices but the same recurring suffix given
the FP8 history. No public route.

The [Q8_0 Long CPU CLI](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#q8_0-long-cli--22-dec)
completed 16,389 input IDs and 128 output tokens. CPU tuning is parked.

The [original 2B Q4_0 Long run](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#original-2b-q4_0-at-16k--19-dec)
passed direct Haswell parity and, separately, ordinary CPU CLI admission
and generation (16,389 input IDs, 101 generated tokens, clean shutdown).
[Q4_K_M](#qwen35-cpu-gguf) on L5, cached Unsloth Qwen3.5 0.8B:
[CPU immutable key pages](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-immutable-key-pages--22-dec)
(diagnostic) won all 128 balanced first-visit QK comparisons.
At 8K / Long, low-delay interleaved forwards saved 1.207 / 2.327 ms
at the median. Long prefill + 64 forwards beat prior Rust by
1.99 / 1.26 s in the two orders. At 8K the result split.
Don't ship this representation: it doubles K and V handle size
and changes provider inputs. Compact key-only storage is parked.
Q8_0 prefill beat Haswell-only at 8K and Long in both orders,
split 1K and 2K.
Only the reverse Q8_0 order had no overlapping work of our own.
[Qwen4 Q8 state-only prefill](#qwen4-35b-a3b-text) is
qualified on X2 CPU. See [current product scope](#7-continuing-from-another-session).
The [private ordered verifier](../plans/serving-and-speculation/TODO.md#exact-speculative-baseline)
now accepts exact compact BF16 readouts through the same transaction.
[The Q4 proxy](../plans/cpu-gpu-optimization/TODO.md#exact-algebraic-execution)
reduced warm ~1K decode time with and without suffix lookup; lookup's
sole hit mismatched there. The sidecar adds 146 MB. No public/default
selection. The same bound certifies no full logits; lossless BF16 tiles
save 23% of bytes on two real matrices, but staged CPU decoding loses.
Keep the codec without an inference selector. State-only BF16 prompt
traversal matched ordinary logits/state and cut private prefill by
24%/20% at Everyday/Standard. The explicit causal BF16 pair shares FFN
weight reads and domain staging while preserving ordinary logits and all
state bits: 18% lower at Everyday and 31% lower cumulatively through
Standard in the measured CPU run. Sharing the GDN projections around the
same ordered recurrence took another 9% off at both contexts in a matched
run. Last-layer K/V-only advance reduced private FP8 Everyday prefill by
3.5%. BF16 retained full last-layer attention: Standard timing was mixed.
The [private causal BF16 verifier](../plans/serving-and-speculation/TODO.md#exact-speculative-baseline)
matched every full-logit packet and all 42 domains with bounded replay.
Accepted bursts took 28–29% less time at 1K/2K; first misses cost 2.4–2.6×.
Borrowing the paired KV history removed copying without changing causal
reductions; accepted bursts took another 5.6%/13.0%/13.1% less time at 1K/2K/4K.
The approved indexed 0.8B now has a bit-exact target-verified private
K=1 MTP path. Decode lost at 1K and gained 10.3% at 2K with higher
acceptance; 2K prefill overhead erased the gain for 24 decisions. Retain
trained proposals and exact controls without a public or default change.
Use the [model checklist](../plans/model-execution/TODO.md#execution-foundations)
for actual remaining work, not older “next” prose.

- [Public support](../../docs/MODELS.md#text-generation): specific Qwen
  BF16 and GGUF file/backend pairs only. Preserve the corrected Qwen3.5
  CPU GGUF default and the separate ReferenceV1 controls.
- [Indexed 2B BF16 CPU](../plans/model-execution/TODO.md#execution-foundations):
  eight decisions matched eager PyTorch. Compact, paired and trained
  K=1 replay matched the Rust target. No public or speed claim.
- [Private Qwen4 CPU](#qwen4-35b-a3b-text): Q4 and Q8 sparse replay and
  SDK lifecycle checked on X2. Q8 native multi-turn text matches llama.cpp;
  two occupied ~2K histories fit at 3 GiB but took ~34 min to first token.
- [Qwen3.5 CPU GGUF](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md):
  modern Haswell parity on 0.8B Q4/Q8 and original 2B Q4 at 16K.
  [Unsloth 2B Q8_0](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#unsloth-2b-q8_0-at-8k-and-16k)
  passed through 16K on X2. Both original mixed GGUFs matched all
  logits and live state at six frontiers through 8,192 + 1 on L5.
- [Surogate FP8](#dynamic-fp8-cpu): independent Standard/4K/8K logits
  and sampled state matched. Private SDK checks covered mixed-length
  requests, cancellation, pressure, cold fit and raw text. HTTP checks
  covered 1K input, 576-token output, usage, both refusal paths,
  retry and shutdown.
- **Stage 3b:** [Unpadded native decode](CURRENT_BASELINE.md#unpadded-decode)
  beat vLLM in observed 2B C8 throughput and P95 completion at 1K/2K,
  both output caps and orders. Length guards, 1K TTFT and other workloads
  still matter. Independent tier eviction stays parked after H8g.

**This is the sole repository-wide continuation guide.** It replaces all
dated handoffs, next-agent prompts, reading inventories and historical
continuation prefaces. It does not replace the technical contracts or the
owning plans. Read the live source and applicable tests before changing a
path; do not reconstruct a previous working tree from a historical note.

## 1. Start here

1. [AGENTS.md](../../AGENTS.md) — binding engineering, host, ownership,
   authorization and verification rules.
2. [Full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md) —
   current roadmap and dependency order.
3. [Plan queue](../plans/TODO.md) — priorities, ownership and open work.
   Read the entire relevant owner TODO, design and directly applicable
   source/evidence before implementing. Read other contracts when their
   boundaries change; no compulsory rereading of retired packs.
4. [Performance baseline](CURRENT_BASELINE.md) — actual measured scopes,
   current comparison method and negative-result navigation.
   Update [Models](../../docs/MODELS.md) when checkpoint, task or backend
   support changes, and [Kernels](../../docs/KERNELS.md) when kernel
   availability, selection or measured optimization changes.

Latest user instructions, live source and actually executed qualification
outrank dated records. The owner TODO is the only detailed checklist.
The [retired context index](../archive/2026-q4/RETIRED_CONTEXT.md) gives
exact historical Git references when earlier rationale or evidence is
needed. No generated handoff, parallel TODO, per-file receipts or repeated
history inventory is required.

## 2. Product and architecture

Build one Rust-owned, modular AI execution fabric, composable from
individual kernels to distributed systems. Achieve competitive real
serving and exceptional eligible hardware/model specialization, without
sacrificing portable correctness or approachable local usage. This is a
measured goal, not a universal performance claim.

- One authenticated source and semantic model definition. Source tensor
  identity, geometry, quantization, tokenizer/processor, adapters, task
  and numerical contract are explicit. Native HF/Safetensors and GGUF
  are primary; ONNX and compiled regions are optional, not a second
  runtime or prerequisite for native execution.
- One source-bound ModelProgram/ForwardPlan and prepared execution
  contract; typed region, value, shape, layout and state effects.
  Lowering and specialized kernels have no per-token semantic
  interpreter tax. Reuse proven native primitives and libraries.
  A closed mathematical region, native ModelAssembly and application
  TaskPipeline are different scopes. Provider capabilities and actual
  numerical qualification govern substitution at a legal boundary.
- One TaskCoordinator/SessionAuthority and independent immutable
  StateRoots with private proposals and complete-domain publication.
  Physical providers own execution and actual completion, not
  publication. Never retry an uncertain/submitted failure as another
  provider. Scope, state, source and arithmetic compatibility precede
  every prefix hit, replay, fork or placement.
- One physical ResourceArbiter and original lease/backing owners;
  immutable readers, paged/contiguous state, COW, tiered residency,
  transfers and scratch have distinct lifetimes under that authority.
  Actual reusable pool backing is not freed VRAM. Unknown completion
  retains handles and charge, fences affected owners, and never
  authorizes timed reclamation or device recovery.
- One shared engine/fair scheduler and Service/SDK control plane.
  The public facade and independent serving library, CLI, TUI, Web
  and MCP use the same native authority. Distinguish cold policy,
  capability, queue admission, session residency, physical step fit,
  logical commit and external delivery. Extend typed media clocks,
  task loops, transport and distributed placement through existing
  ownership seams, not parallel engines.

Core contracts: [engineering specification](../../docs/ENGINEERING_SPECIFICATION.md),
[vision](VISION_SCOPE_AND_PRINCIPLES.md),
[reference architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md),
[minimal execution spine](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md),
[composition](COMPOSITION_AND_EXTENSION_CONTRACTS.md),
[compiler/task](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md),
[state](STATE_CACHE_AND_TRANSACTIONS.md),
[memory](MEMORY_RESIDENCY_AND_IO.md),
[invariants](INVARIANTS_AND_FAILURE_SEMANTICS.md),
[numerics](NUMERICS_QUALITY_AND_BENCHMARKS.md),
[security](SECURITY_AND_RELIABILITY.md),
[structure/naming](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md).
The [original decision register](ORIGINAL_DECISION_REGISTER_2026-10-17.md)
preserves user decisions separately from proposals and open questions.
[Prior-art policy](prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md):
retain attribution and licenses, use our own mechanism/contract names;
no foreign inference engine hidden behind native APIs.

## 3. How the current baseline was reached

| Period | Accepted direction and surviving scope |
| --- | --- |
| Oct 10–17 | Original semantic/compiler design, neutral V3, minimal V4 single-publication spine, optional region providers, topology/routing, V5/V5.1 media/tasks. Packaging and CPU source truth preceded physical GPU work; original Qwen small models progressed through actual source operators, resident execution, shared immutable weights and explicit acquisition. Preserve independent numerical/context limitations and failed hardware/allocator experiments. |
| Oct–Nov | One source identity and actual ownership; model/CPU/GPU, generic engine, facade, platform and serving crates; shared control; Fabric S0–S3/F0–F4 and scoped Q0–Q2 transition accepted. Retired cold-catalog migration did not show useful contention. Deferred model/context/quant/task/transport work belongs to its original owner; migration did not qualify the entire design. |
| Nov 24–28 | Shared closed-region/native provider, prepared physical bindings, state and completion foundations; UX-11D CLI/TUI/Web/serving exit accepted on qualified paths. Populated HIP, source and CUDA scopes remain separately bounded. |
| Nov 29–Dec 3 | PS-F1/F2/F3 common programmable-service foundation accepted. SDK/native attachment, retained operations, authenticated CPU-region and checkpoint contracts; independent later MCP/transport/authoring/composition lanes. Desktop packaging/portability foundational checks delivered; defer further Windows/macOS parity. |
| Dec 5–11 | Linux ROCm first: native rocBLAS/packed GDN, resident source upload, workspace, compact feedback, paged state, wider prefill/decode, ordered attention and measured scheduling/ownership improvements. Keep negative experiments and reusable dormant primitives. Actual matched workload baselines, 64K/80K positional fit and limited sustained generation; not complete model/context/concurrency parity. |
| Dec 11–13 | Practical HIP prefix reuse, reference-aware eviction and opt-in GPU/RAM/SSD placement and restore through H8g on the two small originals. No independent tier eviction or default change. |
| Dec 13–16 | Shared quantized CPU and ROCm execution, authenticated split windows, genuine Qwen4 CPU generation and ordered dynamic FP8 replay. Numerical and physical coverage differ by path. |

Read the [Fabric transition acceptance](../plans/fabric-vnext-transition/TODO.md),
[programmable-service TODO](../plans/programmable-service/TODO.md),
[model execution](../plans/model-execution/TODO.md),
[numerics](../plans/numerics-and-context/TODO.md) and
[platform](../plans/platform-and-release/TODO.md) for exact accepted
and incomplete scopes. The measured [execution history](../plans/model-execution/evidence/PERFORMANCE_HISTORY.md)
and domain evidence retain the tested decisions rather than repeating
the old checkpoint narratives here.

## 4. Active work — quantized execution

### Qwen3.5 CPU GGUF

- `4b7628c5` adds the shared `GgmlBatch` reductions. `7f606cd2` selects
  `GgufArithmetic::Ggml` by default: Log1p GDN, eight-lane attention PV
  for multi-row operations and integer block sums for Q4_K/Q5_K/Q6_K
  from eight rows. The final FFN and decode use vector reductions.
- `e81a790e` [computes only the requested final FFN row](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-final-ffn-crop--18-dec).
  Real 0.8B/2B replay matched full logits and state. Q4_K_M prefill was
  neutral at 989 IDs and 0.9–1.8% faster at 2,047 IDs.
- [CPU profile and recurrent fusion](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-recurrent-state-passes--18-dec):
  two passes per aligned GDN column, with exact full logits and state
  replay. Recent 2K comparison: 21.78 → 21.28 s, with mixed earlier wall
  times. The installed llama.cpp CLI uses OpenBLAS; Haswell alone ran
  faster with exact terminal logits.
- [Eight-column CPU K contraction](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-eight-column-k-prefill--18-dec):
  all 2K logits and state replay matched. Without slab metadata the
  candidate reduced instructions but left cycles flat and wall time mixed.
- [CPU affine K slab metadata](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-affine-k-slab-metadata--18-dec):
  select eight columns for tiled Q4_K/Q5_K; Q6_K and tails retain the
  existing path. Standard prefill took 18.95–19.03 s vs 19.76–22.21 s,
  still behind the 6.31 s Haswell-only control. No wider tile or repack.
  Do not make closing the remaining performance gap a prerequisite for
  independent source/context qualification.
- [CPU paired value attention](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-paired-value-attention--19-dec):
  ordered AVX2/FMA for dense groups at 512+ visible tokens. L5 0.8B
  Q4_K_M prefill: 20.83 → 17.92 s at 2,053 IDs and 373.15 → 289.42 s at
  8,188. Terminal and first-decode logits and state fingerprints matched.
- [Immutable CPU KV validation](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#immutable-cpu-kv-validation--19-dec):
  validate when retaining/importing rows; local QK/PV reuses the exact
  owner's validation. On L5 Q4_K_M, 21.31 → 17.86 s at 2,053 IDs and
  317.95 → 187.05 s at 8,188. Exact logits and all 42 post-decode domains.
- `645859ab` [keeps two cache-blocked Q4_K/Q5_K layouts dormant](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-cache-blocked-affine-k--19-dec).
  Both preserve terminal and first-decode logits and all 42 post-decode
  Rust domains. 6–7% fewer instructions did not give a repeatable 2K gain.
  Quieter L5 window, raw 1,024/2,053 IDs: Rust baseline **7.69/19.44 s**,
  llama.cpp 1.1.1 Haswell-only **5.76/12.31 s**, all 248,320 terminal
  logits exact at each length. Focused tests, Clippy and the isolated
  source phase passed; no full gate or GPU run.
- [Shared causal value panels](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-causal-value-panels--20-dec):
  0.8B Q4_K_M took 7.3% / 9.1% / 5.2% less time than Haswell-only
  at 1,024 / 2,053 / 8,192 IDs. Exact terminal logits in both orders.
- [Eight-input small blocks](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-small-block-stripes--20-dec):
  [Q8_0 activation packing](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q8_0-tiles-and-activation-packing--20-dec)
  reduced Standard pack cost. Keep the eight-input kernel, not the 4×2
  selector. Q8_0 beat Haswell-only at 1K/2K and split 8K under variable
  host load. Preserve four-code grouping, FP32 lane order, 512-ID
  logical batches and 128-ID publication. Use the same raw
  [engineering prefixes](../../tools/serve-workloads/engineering.md)
  (no BOS), four physical cores, opposed orders and the 165 s run cap.
  Haswell uses F32 KV, no BLAS, repack or flash.
- [Direct causal scores](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-direct-causal-scores--20-dec):
  2K → 8K scaled Q8 dots ~4× but QK and grouped PV >20×. Stripe by
  KV head and key range; avoid the blocked score copy. Qwen4 shares
  retained validation for dense and selected KV, not the dense batch
  schedule. Its new wiring has local fixture coverage, not a new X2 run.
- [Worker balance](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-worker-balance--20-dec):
  overlap independent direct projection tiles on the same pool and
  run each GDN head through the full admitted layer span. Keep the
  windowed pack limit. Against Haswell-only: Q8_0 won both 1K
  orders, split 2K and lost both 8K (49.64 / 63.78 vs 44.44 /
  47.95 s). No large sustained skew across Q8, QK or PV workers.
  QK + PV explain ~74–84% of cycles above linear scaling. Runnable
  delay and lower occupancy still matter; do not equate time on CPU
  with useful work.
- [Shared CPU attention locality](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-locality--20-dec):
  normalize and consume each reader pair in one task, keeping KV
  groups parallel. Stage aligned key heads for at least eight AVX2
  pairs of width 256. At 8K, Q8_0 took 41.90 / 45.09 s vs Haswell-only
  43.94 / 43.64. No repeatable 8K lead. Q4_K_M used less CPU time
  at 8K but lost 1.1% wall time against prior Rust across both orders.
- [Dense CPU reader sizing](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#dense-cpu-reader-sizing--20-dec):
  balance pairs, up to 14 readers at 8K and six at 16K in 4 MiB.
  At 8K / Long, mean Q8_0 prefill took 43.99 / 115.47 s vs 45.56 /
  118.21 s for Haswell-only. Both comparisons split. From 8K to
  Long, dot work grows 4× but staged key rows grow 7.86× because
  fewer readers fit.
- [Dense CPU KV groups](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#dense-cpu-kv-groups--20-dec):
  fit up to 28 readers at 8K and 14 at 16K in the same 4 MiB.
  Staged keys per head grew 6.63× instead of 7.86×. Q8_0 averaged
  41.99 vs 43.73 s for Haswell-only at 8K. Long took 109.49 vs
  111.45 s, then 156.87 vs 116.38 s with heavy contention. No
  consistent Long lead. Grouped PV cost more than QK at both sizes.
- [CPU value panels and scaling](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-value-panels-and-scaling--20-dec):
  share panels across four readers with two 128-channel strips.
  At Long, Q8_0 took 120.87 / 127.87 s vs Haswell-only 108.46 /
  125.43 s. Only 3.43 / 3.45 cores occupied vs 3.99 / 3.98.
  Competing builds affected both orders. GGML can use token-axis
  FP32 register tiles for V; our contiguous axis is channels.
- [CPU attention worker waves](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-worker-waves--21-dec):
  at 16K the mean value completion tail fell from 15.55 to 9.47 ms
  in a single-layer diagnostic. Reuse scores across KV passes;
  token-axis packing cost more CPU at all four lengths. Q8_0 Long
  took 104.30 / 107.36 s vs Haswell-only 138.39 / 124.14 s. Both
  prior Rust runs had much more runnable delay. No clean Long A/B.
- [CPU attention score rows](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-score-rows--21-dec):
  keep one score allocation per reader slot for the layer span.
  At 16K, QK setup fell from 13.93 to 3.39 ms. The trailing pair
  finished last only 5/192 times. Long took 117.28 / 119.90 s
  vs prior Rust 106.14 / 119.29 s and Haswell-only 114.77 /
  117.69 s. Both new Rust runs had more runnable delay than prior
  Rust. Reuse won 16/16 isolated 16K layers but lost both 4K and
  8K means. No whole-prompt speedup established.
- [CPU value channel waves](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-value-channel-waves--21-dec):
  in a single wave of reader groups the second strip usually waited
  for the first. Keep all 256 channels together for full quartets
  in that case only. Long Q8_0 took 105.23 / 105.40 s vs Haswell
  124.86 / 115.53 s. Long split vs prior Rust
  (+1.0% / −2.9% time); user cycles fell in both orders.
- [Q4_K_M prefill and feedback](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q4_k_m-prefill-and-feedback--21-dec):
  On four cores, 0.8B Q4_K_M beat Haswell-only llama.cpp in
  all eight direct prefill comparisons. Long took 83.708 / 76.505 s
  vs 97.785 / 97.598 s. Above-linear growth split. Decode was
  slower at every length. At 8K, 64 calls averaged 94.5 / 81.1 ms
  vs 27.5 / 27.3 ms. All logits matched; Rust recovery was exact.
- [CPU single-reader attention](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-single-reader-attention--21-dec):
  Four siblings share each dense value load, with 32 lanes per
  output. Enter the CPU pool once per native GGML token draft.
  Mean ms per step over 64 feedback calls at Long: 168.34 / 190.75
  before, 66.58 / 65.80 with attention alone, 59.12 / 74.48 with
  both changes. Adding the worker scope split at Long. Haswell-only:
  37.27 / 39.24. All logits matched.
- [CPU decode head scheduling](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-decode-head-scheduling--21-dec):
  Reuse the active pool for independent GDN heads. On four cores,
  all four adjacent 2K pairs improved (mean 27.55 → 26.16 ms);
  the wider sweeps were nearly tied there. At 1K p95 rose.
  Keep 128-channel PV. K-block dots took ~75% of sampled cycles
  at 2K; QK and PV together took ~45% at 8K.
- [CPU Q8_K correction reuse](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q8_k-correction-reuse--21-dec):
  Pair signed 16-code sums once in existing x86-64 padding.
  Mean decode time fell in three of four adjacent pairs at each
  of 1K/2K, with varying load. Sharing keys across four siblings
  lost at 8K. At 2K, copying recurrent banks and checking state
  at publication cost ~3.2 ms per token.
- [CPU private recurrent proposals](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-private-recurrent-proposals--21-dec):
  On shared banks, workers decay the prior into a disjoint private
  bank without a serial copy or clear. Three of four adjacent 2K
  comparisons improved; 1K and 8K split; Long lost both orders.
  The tied Q6_K readout took ~6.2 ms of the ~7.6 ms of Q6_K work
  in a separate 2K run.
- [CPU Q6_K scale reuse](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q6_k-scale-reuse--21-dec):
  One signed expansion per block for the correction and products.
  2.1% fewer retired user instructions at 1K+2K including prefill.
  Without head timers all four adjacent 1K decode pairs improved;
  2K split. Long prefill + 64 took 90.16 / 88.46 s vs 105.10 /
  91.55 s before. Contention affected both orders. No isolated
  readout gain: head timers showed slower 1K with heavier load.
- [CPU packed affine K scales](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-packed-affine-k-scales--21-dec):
  AVX2 byte shuffles plus single-reader key and value lookahead.
  Against `7f06dc8e`, mean decode CPU fell 5.0% at 8K and 10.1%
  at Long. Wall time fell 1.7% / 0.3%, but rose 5.1% at 2K.
  Recheck 8K prefill under comparable load. No decode parity.
- [Shared Q8_K projections](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-shared-q8_k-projections--21-dec):
  Four-token weight reuse across all 15 Q8_K-backed formats.
  Against `30a3c6b4`, 2K prefill fell 46% / 22% / 61% on derived
  Q2_K, IQ4_XS and grid/ternary mixes respectively. Grid decode
  improved. IQ4_XS and Q4_K_M decode varied with host load.
- [Shared small-block projections](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-shared-small-block-projections--21-dec):
  Four-input coverage now includes all 24 unscaled GGML formats
  and externally scaled NVFP4. Fixed dense IQ4_NL rounding: exact
  Haswell logits through 64 steps at 1K/2K. At 2K, Q1_0, Q2_0 and
  MXFP4 prefill fell 28% / 32% / 59% vs `6b66930f`. All three beat
  Haswell for prefill + 64, none for decode alone. The quieter
  2K rerun of `30a3c6b4` vs `6b66930f` did not reproduce the earlier
  decode losses. On the subsequent `6b66930f` → `9b59c6fa` repeat,
  Q4_K_M still lost 2.7% at 2K and IQ4_XS split.
- [Streaming packed readout](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-streaming-packed-readout--21-dec):
  two-row lookahead and worker-local checks reduced mean Q6_K
  readout time 2–4% at 1K through Long. Won 228/256 paired calls.
  No consistent whole-token gain. At Long, QK alone took 12.59 ms
  per token, about twice the readout time.
- [Streaming paired QK](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-streaming-paired-qk--21-dec):
  finish all pairs per key, hint four keys ahead, share adjacent
  KV heads when enough stripes remain. Mean QK time in paired
  trials fell 7.87 → 6.61 ms at 8K and 12.73 → 10.51 at Long.
  The second call always won at 1K/2K. No consistent whole-token
  win against `b93cf120`. The matched-load 8K prefill recheck
  below still lost 0.9%, much less than the first sweep.
- [Paired PV lane updates](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-paired-pv-lane-updates--21-dec):
  Two rows 32 apart share one accumulator visit. Same 128-channel
  strips and 32 lanes. PV took 5.48 → 4.94 ms at 8K and 12.68 →
  12.07 at Long in paired trials. Only Long won both order means.
  Full decode split at Long. A quieter repeat still lost
  0.15–0.24 ms per step at 1K–8K vs `fa0699f2`.
- [Whole-head softmax](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-whole-head-softmax--21-dec):
  From 32,768 dense scores and two heads on an existing AVX2/FMA
  worker pool, fill disjoint rows without a serial clear. Paired
  wall fell 0.616 → 0.434 ms at 8K and 1.497 → 0.877 ms at Long.
  CPU rose 0.77 / 1.14 ms. Both short cases stayed serial.
  Long decode beat `c4633efe` in both orders, one with much
  less runnable delay. 8K split. In the adjacent repeat, mean
  rose 34.33 → 34.97 ms and p95 rose 37.44 → 42.39 ms.
- [Recurrent validation](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-recurrent-validation--21-dec):
  Parallel draft checks won 256/256 paired calls. Splitting prior
  checks also cut scan time, but the combined path used more CPU
  in seven of eight orders and lost six on whole-token latency.
  Runnable delay varied. Keep the shared primitives without
  enabling them in Qwen3.5.
- [Sibling GEMV](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-sibling-gemv--21-dec):
  GDN, Q/K/V and FFN gate/up share compatible activation packs.
  At 8K, first projection estimates fell 9.03 → 8.38 ms per token.
  Whole-token decode beat `844ba441` in both orders at 1K and 2K,
  with less runnable delay. 8K split. At Long both medians fell
  but means rose 2.82 / 0.56 ms with more delay. Recheck under
  lighter load.
- [Narrow K rows](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-packed-sibling-rows--22-dec):
  128 KiB ranges and four-row T1 reduced projection wall and CPU
  in all 32 rotations. Full decode beat `875d2a98` in both orders
  at 1K–8K but **lost all three Long comparisons**. The adjacent
  repeat took 49.77 → 53.86 ms.
- [Matched Long drafts](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-mid-width-k-rows--22-dec):
  Narrow streaming won sibling time on 105/128 matched drafts.
  Median paired draft time fell ~0.17 ms in both rotations.
  Means split. One eight-step block lost time across several
  operators while runnable delay rose. That loss did not repeat.
  For mid-width rows, two-row T1 improved GDN and attention
  output time in both visit orders. Leave FFN down unchanged.
  Against `78e9dbbd`, Long means fell 51.65 → 47.54 and
  56.80 → 46.93 ms. At 8K both orders used more CPU.
- [Exclusive KV append](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-exclusive-kv-append--22-dec):
  Count uniform rows without scanning. Move the lists into
  immediate drafts and restore the prefix on failure. Escaping
  drafts and snapshots keep separate lists. Alternating at Long,
  setup + publication fell 6.48 → 1.06 ms. Full decode calls
  won 32/32 adjacent pairs but prefill chunks only 30/64.
  On identical chunks reuse won 86/128 at 8K and 21/32 Long
  replays. The larger separate-build prefill losses at 2K and
  8K vs the old clone path remain unexplained. Keep one policy.
- [Serial finite checks](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-serial-finite-checks--22-dec):
  The portable exponent mask beat the old fold on 396/448
  drafts. The AVX2 unsigned max won 447/448. First-visit
  means fell 0.969 → 0.781 ms. Keep both state checks.
  First decode improved in all eight comparisons but CPU
  per call rose in six. Long decode still trails Haswell-only
  (41.64 vs 36.77 ms).
- [Private GDN columns](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-private-gdn-columns--22-dec):
  AVX2/FMA workers finish one 128-wide local column before
  writing proposal storage. No change to prior or publication
  checks. Median paired proposal time fell ~0.25 ms/token.
  Against `5bbae14a` decode means won 2/8; adjacent Rust
  comparisons split at 1K and 2K, won twice at 8K. Every
  decode win also had lower runnable delay. On recheck the
  adjacent raw orders split at every length. Both Long wins
  coincided with much lower delay. Raw prefill lost 5/6,
  always with more delay.
- [Attention validation](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-validation--22-dec):
  Share one bit-exact scaled-pair check for both QK and softmax.
  PV separately checks the unsigned maximum on AVX2. At Long the
  three checks together fell 513 → 342 µs/token on first visits.
  Keep both planes and the two-round normalizer. Mean decode
  time improved in 3/8 runs vs `831032b2`. At 8K, decode wall
  and CPU time rose in both orders despite both prefill wins.
  Long prefill lost twice with much higher runnable delay.
  Recheck vs `831032b2`: 8K decode and Long prefill were faster
  in both orders, 8K prefill and Long decode slower in both.
- [Convolution proposals](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-convolution-proposals--22-dec):
  On shared native GGML histories, build the raw row and shifted
  triples in one pass. No new dispatch or unsafe writes. Avoids
  copying 1.27 MiB/token here. Portable unzip won 382/384
  paired totals, saving 19–47 µs/token on first visits.
  Mean decode beat `351af3ce` only in 2/8 runs, both with less
  runnable delay. CPU time per decode rose in 7/8.
  Adjacent recheck: all three raw lengths split. At 8K with
  similar delay, means differed by 0.06 ms. Long was faster
  in the one order checked.
- [Grouped RMS](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-grouped-rms--22-dec):
  After one input check, AVX2 workers transpose rounded FP32
  squares to keep four independent FP64 head sums in order.
  The transpose won 234/234 paired totals. First visits fell
  from 167–170 to 76–83 µs/token. Both attention and GDN
  use the shared path; two KV heads still reduce serially.
  Against `686d32f8`, the change lost all three raw decode means
  forward and won all three in reverse. At 8K it took
  52.09 / 33.19 ms vs 37.66 / 35.35 ms before.
  At Long, mean decode rose from 53.99 to 64.75 ms forward
  and from 41.12 to 45.08 ms in reverse. CPU per call also
  rose by 37.36 and 8.47 ms. Don't attribute the loss to
  runnable delay alone.
- [Long recheck and direct CPU SiLU](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-silu-and-long-recheck--22-dec):
  Long RMS lost both separate runs again. Interleaving the
  schedules within one session at similar delay: 738.44 →
  732.34 ms per 128-ID slice, 40.53 → 40.75 ms per decode.
  Keep ordered RMS. Write SiLU directly with the optional
  multiply after FP32 division. This won 183/183 paired live
  totals. Against `a33849ff`, prefill and total span won 5/8,
  mean decode 4/8. At Long the span fell 84.51 → 78.37 s
  forward but rose 78.30 → 82.23 s in reverse. The faster
  run had less delay in each order.
- [CPU decode gap](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-decode-gap--22-dec):
  At 1K–2K the serial prior and draft checks took 1.52–1.57 ms
  per call vs ~0.04 ms for worker entry and return. Keep both
  validation boundaries. At 8K the instrumented decode means
  split; Haswell used more CPU forward, Rust had more runnable
  delay in reverse. At Long, QK trailed by 2.32–2.66 ms
  in the quieter runs. Prefetching eight keys ahead instead
  of four saved 0.16 ms on first visits. No production change.
- [CPU QK lookahead](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-qk-lookahead--22-dec).
  Prefetch eight keys ahead for one reader. Compared with four,
  decode improved in both orders at 8K and Long but slowed
  in both at 1K and 2K. On low-delay interleaved calls the
  median savings were 0.021 ms at 8K and 0.236 ms at Long.
  Direct stores showed no consistent gain. Contiguous rows
  won every layout replay, excluding copy cost.
- [CPU QK final-line hint](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-qk-final-line-hint--22-dec):
  One T0 at the last word of the upcoming span covers the
  partial line on ~75% of rows. At 8K and Long, quiet whole
  calls improved by 0.129 / 0.079 ms at the median but Long’s
  quiet mean rose by 0.080 ms. Dense rows beat the slabs in
  every replay, excluding construction.
- [16K CPU Q4_K_M](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#16k-cpu-q4_k_m--18-dec):
  16,389 input IDs, exact 110 decisions through EOG, exact Rust cancellation
  and replay. [Cold CPU fit](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cold-cpu-fit)
  now prices packed execution: 3.85 GB instead of 15.82 GB at 18,432 slots.
  The existing CPU CLI completed the Long prompt with 109 emitted tokens
  at its 128-output cap.
- [16K CPU Q8_0](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#16k-cpu-q8_0--18-dec):
  same 16,389 IDs, 164 exact Haswell decisions through EOG, exact Rust
  cancellation and replay. Direct CPU only.
- [Original 2B Q4_0 at 16K](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#original-2b-q4_0-at-16k--19-dec):
  same prompt, 102 exact Haswell decisions through EOG; Rust cancellation,
  stale refusal and all 42 domains replayed exactly. The ordinary CPU
  CLI at 18,432 slots emitted 101 tokens under the 128-output cap and
  shut down cleanly. No GPU run.
- [Further Haswell controls](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#ggml-projection-corrections):
  use full output width for dense F32/F16, vector arithmetic for
  routed floats, and per-expert eight-row thresholds for all tiled K/IQ
  types. Do not repack Q4_0 in GGML mode.
- The engine, CPU/planned sessions and diagnostics pass the logical
  prompt offset and total to `prefill_prompt_chunk`. Use it when splitting
  one prompt. Logical microbatches of up to 512 tokens select arithmetic,
  not the scheduler quantum or 32-row memory tile. Separate
  `prefill_transaction` calls can legitimately round differently.
- `new_reference_session()` / `open_reference()` retain ReferenceV1 for
  checkpoint I/O and GPU comparison controls. The default and explicit
  vector Log1p support local snapshots, not ReferenceV1 checkpoints.
  Do not migrate state implicitly or infer GPU parity with the new default.
- [Direct comparison](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#ggml-cpu-default):
  original Unsloth 0.8B Q4_K_M and Q8_0, 1,029 and 2,053 prompt IDs,
  unmodified batched llama.cpp 1.1.1 Haswell, F32 KV, no flash attention
  or weight repacking. Whole prompts and the repeat with 31-token slices
  each matched all **432 decisions including both stops** and **107,274,240
  FP32 logits** bit for bit. This resolves the four reported failures.
  Other inputs, endpoint parity and cross-engine state remain unverified.
- Strict CPU/model Clippy and 332 selected release tests passed, including
  real 0.8B/2B state replay, rollback, tracing and checkpoint rejection.
  All 13 phases of the isolated `scripts/check.sh` passed on `7f606cd2`.
  No pending checks for this CPU fix. No hosted CI or physical GPU run.

### Earlier quantized execution results

[Resident HIP GGUF](../plans/model-execution/evidence/ROCM_RESIDENT_GGUF_2026-12-14.md): X2 gfx1151
Qwen3.5 0.8B Q8_0 and mixed Q4_0, uncached greedy `serve` through
Everyday and Standard. Fused activation preparation, not a new matmul.
Single-rounding GDN (`becbd065`) fixed Q8_0 Standard output 64:
CPU/HIP logits and state matched at 129 sampled positions. All 1,369
generated IDs and 22 output hashes matched ReferenceV1 in free generation.
In that run ordinary context was 512. Larger capacities were diagnostic:
2304 served; 4096 tested with short inputs, not a full prompt.
See the [example](../../docs/OPENAI.md#start-a-local-server).

[Original Q4_K_M](../plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md):
Q4_K/Q5_K × signed Q8_K, existing Q6_K embedding/tied head and
Q8_0. Uncached C1 matched CPU on 11/11 requests and 419 IDs.
Same-file llama.cpp HIP still much faster with differing continuations.

[Mixed Q2_K/Q3_K](../plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#mixed-q2_k-and-q3_k):
690/690 IDs matched CPU. Repetitive output; not a quality result.
On Standard, 105 of 113 seconds went to first token.

[Q1_0/Q2_0](../plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#q1_0-and-q2_0):
820/820 IDs matched CPU. Poor text; serial prefill still dominates.

[IQ4_NL × Q8_0 and IQ4_XS × Q8_K](../plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#iq4_nl-and-iq4_xs):
585/585 IDs matched CPU. Standard TTFT still 93–94% of elapsed time.
[Selected direction](../plans/cpu-gpu-optimization/TODO.md#quantized-rocm-and-qwen4-35b-a3b):
shared native execution, upstream GPU kernels first. On gfx1151 the
initial Q8_0/Q4_K_M foundation uses 16/8-position tiles and scalar
tails, four-column packed products and one-column decode. On the
[122-token trace](../plans/model-execution/evidence/ROCM_GGUF_MATRIX_2026-12-14.md#real-prompt-trace)
projections took 70.06 ms and RMS 38.50 ms summed. Standard still
spends 81–86% of elapsed time before first text. The first Short after warmup regressed
against eight-row tiles. This predates ordinary 4K admission.

[TQ1_0 and TQ2_0 × Q8_K](../plans/model-execution/evidence/ROCM_GGUF_TERNARY_2026-12-14.md):
same packed tiles and vector decode. Two different encodings of the same
ternary values, not published checkpoints. The llama.cpp HIP comparison
is hybrid: all 186 ternary matrices ran on CPU despite 25/25 offload.

[Q5_0/Q5_1](../plans/model-execution/evidence/ROCM_GGUF_Q5_2026-12-14.md)
share packed dot4 but use distinct Q8_0 and Q8_1 activations. Only
Q5_1 consumes the half-rounded sum. Check actual activation identity
before reusing a sibling's prepared blocks.

[IQ1/2/3 grids and MXFP4](../plans/model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md)
complete the 24 GGML weight projection implementations without external
scales on Linux gfx1151. [All 24 now have packed tiles and decode](../plans/cpu-gpu-optimization/TODO.md#cross-backend-optimization-reuse).
Only Q8_0 and Q6_K have GGUF embedding
paths here. No general checkpoint or quality claim.

[HIP kernel IDs](../plans/model-execution/evidence/ROCM_HIP_LAUNCH_HASHES_2026-12-14.md)
use compile-time source hashes, not a per-launch scan.
[GGML NVFP4 and F8_E4M3](../plans/model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md)
and optional Q8_0 output scales work in CPU source projections only.
Bare descriptors and Qwen3.5 projection plans refuse these scales.
[Split GGUF windows](../plans/model-execution/evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md)
bind authenticated shard-local extents. All 320 Q8_0 tensors matched
original and merge. A synthetic table passed reads across 4 and 8 GiB.
Use `SnapshotDescriptorLease::prepare_split_gguf_windows`; the ordinary
plan open refuses all external scales.
[Qwen4 text roles and lookup](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#source-and-lookup-controls):
`qwen4::TextSource` checks the original config and split roles.
Integer history matches 256/256 diagnostic indices. Grouped gathers
passed a small Q4_0 family, not genuine weights or staging benchmarks.
[Causal indexer](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#causal-indexer):
`TextSource::indexer` stages one contiguous layer. Use
`IndexSelection::positions` in KV order. Earlier groups win exact
cutoff ties; PyTorch can differ.
[Residual streams and experts](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#residual-streams-and-experts):
`TextSource::residuals` binds the trunk. `ResidualAttempt::step` takes
the per-layer attention/GDN operation and returns the gated readout.
[Text traversal](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#transactional-text-traversal):
`TextSource::session` binds GDN, selected KV, QSA and PLE under one
`SessionAuthority`. Commit or drop the complete `TextAttempt`.
[Native tokenizer](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-token-protocol):
check all three original files independently. No BOS or compatibility fallback.
[Scaled lookup](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#scaled-lookup):
`TextSource::open` binds PLE as a lookup. Synthetic Q4_0 and
F8_E4M3 match GGML with one F32 multiplier after row selection.
[Bounded CPU generation](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-cpu-generation):
`NativeTokenizer::greedy` creates its own source-bound session.
`next_token` commits before returning raw bytes. Distinguish both stops
from length and PLE history reset.
[Resumable prefill](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#resumable-prompt-ingestion):
`begin_greedy` and `begin_greedy_text` admit without advancing.
Drive `prefill_step` until `None`; retry on the same committed root.
[`begin_owned_greedy`](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#generation-across-worker-yields)
keeps the admitted source and tokenizer across worker yields. Token
bytes borrow the run. The original borrowed API remains available.
[Retained state](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-state-admission):
one host reservation for KV, QSA and recurrent banks, separate from
operator scratch. Synthetic 8,192 and 16,387 capacity; 17 tokens run.
[GDN gate correction](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#gdn-output-gate-correction):
sigmoid after RMS, SiLU convolution. Rebuilt the three-block control
with the configured Transformers gate. All 272 logits within 1e-5.
[Split dense projections](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-dense-projections):
`VerifiedProjection` pairs each tile with scalar or absolute-row factors.
Synthetic FP8 trunk/readout, Q8_0 indexer and scaled PLE replayed bitwise.
[Routed scales](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#routed-expert-scales):
`VerifiedExperts::select` binds original IDs, not rank. All three layouts
matched GGML. Dense-only opening still rejects routed scales.
[Native streaming](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-text-streaming):
`NativeTokenizer::greedy_text` returns one `TextStep` per decision.
A step can have a token but no complete text or flush text at a stop
without counting another token. The raw `greedy` API remains available.
[Paired snapshots](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#paired-cache-snapshots):
`NativeTokenizer::from_snapshots` takes a held original lease, split
weight descriptors, two approved manifest digests and one host budget.
The [framed X2 check](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#framed-release-stream)
covered native IDs, refusal, staged prefill, cancellation and output.
[CPU GGUF input reuse](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-gguf-input-reuse):
split tiles write into the final result. Qwen4 siblings share compatible
activation packs. [CPU source GDN](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-source-gdn)
cut direct Qwen3.5 forward times with exact Rust logits and state.
In that short comparison only diagnostic Log1p matched every logit.
[CPU attention values](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-values)
read dense and selected KV directly with the original padding and signs.
[Bounded prompt gathers](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-prompt-gathers):
the residual stack borrows prompt IDs and stages token and PLE rows
within one transaction. No extra publication or readout. Cross-window
replay and rollback passed on synthetic data.

[CPU foundation sweep](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-foundation-sweep):
328 selected tests and all 13 isolated workspace phases passed.
At 1K/2K, llama.cpp was faster and ReferenceV1 greedy outputs differed.
[CPU prompt batches](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-prompt-batches):
Qwen3.5 uses up to 32 positions. [Native CPU matrix prefill](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#native-cpu-matrix-prefill)
shares packed blocks across four positions on AVX2/FMA/F16C for eight
codecs. Short original Q4_K_M / Q8_0 prefill improved against batched
dots with exact state and logits.
[Split prompt batches](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-prompt-batches):
Qwen4 uses the same projection kernels and dispatches selected rows
by expert. Synthetic 32 + 2 matched serial final logits bitwise.
Causal state and ranked accumulation stay ordered.
[CPU matrix–vector decode](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-matrix-vector-decode):
short single-token forwards improved in both orders on both originals
with exact Rust state and logits. llama.cpp remains faster.
[Tuned CPU comparison](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#tuned-cpu-comparison):
328 extended checks passed. At 1K/2K, prefill took 57–66% less time
than earlier Rust samples but still 3.76–5.11× as long as llama.cpp.
ReferenceV1 outputs differed on both files. At 1K, diagnostic Log1p matched
serial llama.cpp on all 176 decisions and full logit vectors.
All 13 isolated workspace phases passed on `64cb899d`.
[Grouped CPU attention](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-grouped-attention):
single-pass KV validation and tiled QK/PV reduced 1K/2K prefill
time by 23–44% vs `2b09ef42` in both orders. Rust logits and state
matched bitwise. No new llama.cpp or decode comparison.
[Packed CPU projections](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#packed-cpu-projections):
workers split output rows and reuse weight stripes. AVX2 prepares Q8
scales and codes with the first signed maximum for Q8_K. At 2K,
Q8_0 took 3.5–4.1% less time outside a contended run; Q4_K_M was
close. All Rust logits and state matched bitwise.
[CPU GDN heads](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-gdn-heads):
the direct CPU path validates the whole recurrent bank once before
mutation. External providers still return fully checked proposals.
Both originals matched `e90331f0` bitwise at 1K/2K. Competing builds
make the timing inconclusive, including a slower 2K Q8_0 sample.
[Pre-fix comparison](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#assembled-cpu-correctness):
`c271ae43` passed 330 selected tests and the workspace gate but missed
all four greedy comparisons. Log1p alone matched serial llama.cpp at 1K.
[Controlled substitutions](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#isolating-batched-prefill)
isolated the two batched reductions. These diagnostics were not the
acceptance reference.

[GGML CPU coverage](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md):
24 packed weight types, including all current K and IQ weight dots,
Q1_0/Q2_0, Q5_0/Q5_1, ternary and MXFP4. Eight disposable Qwen
diagnostics and both published GGUF controls matched all 16 full
logit vectors and 12 generated IDs per file with the Rust session
option `GgufSoftplus::Log1p`. Q2_K and ternary diverged from v1.1.1
under ReferenceV1. The new batched default was not qualified on those files.
Derived diagnostics are not recommended conversions.

[Current sources and results](../plans/model-execution/evidence/CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md)
and [open model work](../plans/model-execution/TODO.md#execution-foundations).
L5 has the original mixed GGUFs plus Unsloth Qwen3.5 0.8B Q4_K_M
and Q8_0. Both new GGUFs run on CPU; use the explicit original Qwen
sidecars. Packed Q4_K, Q5_K and Q6_K join Q4_0/Q4_1/Q8_0 on
AVX2+FMA+F16C. Same-input GGML rows exact; independent llama.cpp
top-1 matched the short trace, not every logit with ReferenceV1.
[Surogate 0.8B dynamic FP8](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-replay-and-recovery--16-dec)
matched ordered PyTorch on every aligned and free logit and all 42
free-run state domains on the short controls. Separate `bmm`: 37/39 top-1.
Not enabled in `run` or `serve`.

### Prefix reuse and retention — previous selected lane

The [ordered serving checklist](../plans/serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention),
[prefix contract](../plans/serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md)
and [local tier design](../plans/memory-and-streaming/LOCAL_PREFIX_TIERS.md)
are the implementation owners. The existing kernel work remains parked.

Accepted native HIP original BF16 Qwen3.5 0.8B/2B scopes:

- Practical bounded resident prompt/multi-turn reuse, LRU/FIFO and lazy
  TTL, actual vector/page pressure retirement, independent root/COW,
  listener-scoped authorization, reload/cancel/late readers.
- Reference64 is a separate admitted arithmetic identity. Canonical
  aligned prefill roots enable bounded active identical/divergent
  prefix sharing and historical adaptive learning (including partial
  hits). The decode-origin versus fresh-prefill discrepancy is inherited
  arithmetic behavior; `9bca78e2` constrains reusable roots to canonical
  prefill. Preserve the conservative fallback; do not describe private
  decode continuation or generated history as generally reusable.
  Evidence at `9c08ab50` and `731d1b31`.
- H1/H2: exact native host images, opt-in idle GPU→RAM placement,
  immutable upload reuse, one bounded selected fair-prefill live RAM
  promotion using existing idle backing. No general live demotion,
  fresh backing during promotion, automatic pool trim or UMA credit.
- H3a/H3b: explicitly owned anonymous SSD extents, actual checked byte
  quota/free floor and digest; idle-only SSD spill/restore with original
  scope/Ready authority. No live disk IO, durable session persistence,
  or cross-device restore.
- H3c/H3d: both small models 60/60 paired exact HTTP outputs in the
  recency/TTL/mixed study (120 requests/12 lifetimes). LRU saves 8192
  steps in the measured serial trace. Competing restore frontiers
  at 8192/16320: 180/180 logits, 60/60 all-state checks exact;
  nearby resident64 wins, SSD512+ wins, middle crossover depends on
  context/model. No universal size or cost heuristic.
- H3e `e7c448e5`: only opt-in idle SSD at canonical aligned Reference64
  8192..16320 can prefer an eligible resident root within one 64-token
  chunk. Both models 188/188 full logits, 68/68 full states, physical
  guards and 12/12 matched HTTP outputs exact. TTFT 0.8B 146.828→63.798ms,
  2B 160.356→130.669ms; one extra64-token replay avoids disk restore.
  No general decode/throughput win, default or kernel change.
  All 13 workspace phases passed across original and same-source
  resumed runs. See [H3e qualification](../plans/memory-and-streaming/evidence/ROCM_CONSERVATIVE_TIER_SELECTOR_2026-12-13.md).

- [H4 heterogeneous backing and feasible local placement](../plans/memory-and-streaming/evidence/ROCM_SIZE_AWARE_PLACEMENT_2026-12-13.md):
  both models LRU/FIFO26/26 exact, LRU saves16384 steps at equal
  capacity. Eight physical pressure arms pass; independent singleton
  costs320 replay vs254, shared ancestor singleton costs192 vs254.
  Reject unconditional fewest-victim selection. Idle SSD feasibility
  fix20/20 exact HTTP pairs, same work, occupied3168→2412 pages
  (94.5MiB capacity), host/disk charge increases; <1% single-trace
  wall cost. Both physical guards and all13 final workspace phases
  pass. No net UMA saving, default/pressure/kernel change.

- [H5 bounded recompute-value retention](../plans/memory-and-streaming/evidence/ROCM_RECOMPUTE_RETENTION_2026-12-13.md):
  explicit resident-only Reference64 policy; no default change. Real
  page/vector pressure and exact replay select surviving-compatible
  marginal work (independent254, shared254→192, vector128→64).
  Both models84/84 exact HTTP policy comparisons,126 requests/six
  lifetimes. Recompute saves23488 steps vs LRU,39872 vs FIFO, with
  higher peak occupied pages4704→5376 at equal admitted capacity.
  Hot short F2/F3 lose hits; frequency/admission remains necessary.

- [H6 bounded reuse protection](../plans/memory-and-streaming/evidence/ROCM_PROTECTED_RECOMPUTE_RETENTION_2026-12-13.md):
  explicit resident Reference64 `recompute-protected` adds one
  Boolean per entry and half-capacity second-use protection. Actual
  hot-short pressure replay384→320; pinned fallback and exact retry.
  Both models150/150 exact comparisons,200 requests/eight lifetimes.
  H5 first21 work improves2048, both hot-short misses removed, long A
  preserved, peak occupied5376→4704 pages. Extended25 phase shift
  regresses5120 steps vs recompute because scanned X8K must replay.
  Keep both opt-in, no default or kernel change.

- [H7 publication-aware aging](../plans/memory-and-streaming/evidence/ROCM_AGED_RECOMPUTE_RETENTION_2026-12-13.md):
  explicit resident `recompute-aged`, no new per-entry metadata.
  Recent protection preserved; stale-pressure replay384→128.
  Strict admission screen448→512 with four repeated refusals:
  reject unconditional lower-value admission. Both models232/232
  exact,290 requests/ten lifetimes, original H6 controls unchanged.
  First25 saves8192 vs H6,3072 vs H5; full29 saves3072 vs H5.
  Peak occupied5376→4704 pages, hot F/G, long A and shifted X hit;
  old D later misses. All13 gates pass. No default/kernel change.

- [H8a independent tier costs and nearby RAM restore](../plans/memory-and-streaming/evidence/ROCM_NEARBY_RAM_RESTORE_2026-12-13.md):
  existing opt-in idle SSD aligned8192..16320 can prefer nearby
  RAM64 after resident miss, original Ready/capacity fallback.
  Both models342 full logits/114 states exact, guards passed.
  Natural target28/28 exact, +64 steps, SSD restores3→1, first
  and repeated E faster, occupied pages2412→3180, disk charge
 242614272→121307136B. Mixed six-entry controls/candidate exact,
  one demotion/no restores or spills. Combined144/144 paired,
 230 requests/ten lifetimes. All13 gates. No tier eviction change.

- [H8b survivor-aware full-cache placement](../plans/memory-and-streaming/evidence/ROCM_FULL_CACHE_PLACEMENT_2026-12-13.md):
  one-insertion FIFO/LRU conservative survivor view, no early eviction
  or future quota credit; demotion and spill revalidate exact survivor.
  Actual4 native arms release192 pages/one vector, retain through
  actual admission, refuse imminent transfer, exact6 restores.
  Both models144/144 paired,144 new requests/six lifetimes.
  Mixed6 work/cached unchanged, peak4704→4608 occupied pages,
  RAM restores0→2, SSD0→3; small F off-tier TTFT increases.
  Nearby8 unchanged; all13 gates. Original defaults unchanged.

- [H8c reuse-aware placement](../plans/memory-and-streaming/evidence/ROCM_TIER_PLACEMENT_VALUE_2026-12-13.md):
  existing reuse Boolean, exact successful restore only, cold
  logical order unchanged. GPU rank by reuse/unique reusable bytes;
  optional SSD spill excludes reused RAM, smallest sufficient
  unrestored image. Eight physical ranking arms, original guards.
  Rank-only58/58 screen rejected: extra LRU spill, same hot-F disk.
  Refined144/144 exact,144 requests/six lifetimes, mixed work and
  peak occupied4608 unchanged; RAM2→5/SSD3→0 restores, later F
  faster; final occupied higher. Nearby8 work preserved; all13 gates.

- [H8d successive-admission spill screen](../plans/memory-and-streaming/evidence/ROCM_SUCCESSIVE_ADMISSION_SPILL_SCREEN_2026-12-13.md):
  two-admission survivor horizon passes native refusal and positive
  movement guards; all13 gate phases,144/144 exact pairs. All
  observed placement/work unchanged; same unused LRU spill.
  Reject selector, keep original H8c source and defaults.

- [H8e repeated idle RAM restore](../plans/memory-and-streaming/evidence/ROCM_REPEATED_IDLE_RESTORE_2026-12-13.md):
  opt-in native HIP Reference64 only. A prior successful reuse of
  the same retained entry can keep the already committed checkpoint
  on a direct idle RAM hit. Original metadata admission and page/vector
  owners; no extra upload, setting, change to selected live RAM
  or live SSD. Exact revalidation, replacement, expiry and pin guards.
  Original mixed/nearby 144/144 exact. Mixed RAM restores 5→3, both
  later short F hits faster; one more cold demotion and slower shift X.
  Nearby D retention adds GPU backing without a later hit here.
  Repeated 8K LRU 22/22 exact, uploads 8→2, median hits 3–8
  ~11ms faster on both models. All 13 workspace phases passed.

- [H8f optional SSD spill value](../plans/memory-and-streaming/evidence/ROCM_IDLE_BACKING_SPILL_VALUE_2026-12-13.md):
  keep H8e ranking. Skip optional writes when idle GPU pages **and**
  vector sets cover the selected singleton's marginal gain. Both
  small models: mixed LRU spills 1→0, demotions 7→4, RAM restores
  3→1. Faster 2K revisit and F repeats, slower first F. FIFO, nearby
  and stable 8K placement unchanged. 166/166 original pairs plus
  58/58 reverse-order mixed LRU, all 13 gates. Full-cache pressure
  still permits useful spill and subsequent demotion. No new defaults.

- [H8g direct export value](../plans/memory-and-streaming/evidence/ROCM_DIRECT_EXPORT_VALUE_2026-12-13.md):
  under logical admission pressure, skip a larger full-image export
  for a smaller cold miss when the first append fits. Both models:
  faster B and F1, two extra F uploads in LRU, earlier pool growth,
  same peak and work. No throughput claim. Pressure still demotes.

### Qwen4-35B-A3B text

**Historical CPU checkpoint.** The route, host and device restrictions
in this section are superseded by [current X2 guidance](#7-continuing-from-another-session).

Ordinary greedy CPU generation is qualified on the checked inputs,
not general chat, product routing, drafts, vision or a physical GPU.
[Short Q4 traces](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#corrected-short-cpu-traces)
matched Haswell on the checked recurrent, lookup and KV state. After
the tied-expert ordering fix, [all 20 readouts and sparse masks through 2,066](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#multi-batch-sparse-continuation)
matched as well. Fresh sparse prefill and continuation matched through
2,090 on Q4 and on [a separate Q8 run](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-sparse-prefill-and-retry).
[State-only Q8 prefill](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-state-only-prefill)
skips unused final-layer output and matches all continuation logits at
frontier 1,055. [Q8 sparse state updates](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-sparse-state-replay)
matched on captured inputs to all 40 layers. No whole-session state or
Flash-Next claim. Do not repeat accepted CPU sweeps without a relevant change.

1. Start with the [model TODO](../plans/model-execution/TODO.md#execution-foundations),
   [source choices](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#inputs-and-ownership)
   and [remaining checks](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#text-semantics-and-remaining-checks).
   [Logical GGML prefill](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#logical-ggml-prefill)
   uses `TextSource::ggml_session` or `Prefill::Ggml`. Expert counts span
   physical tiles. Keep complete logical batches together; numeric chunk
   arguments still use vector arithmetic. Short genuine CPU replay passed
   rollback and streaming. Keep `run` and `serve` disabled.
2. [Component acquisition](../plans/model-acquisition/README.md#explicit-components)
   accepts one pinned `tiktoken_text` supplier for both roles. Scripted
   split resolution and offline reopening passed. Never substitute a
   compatibility tokenizer or an all-Auxiliary bundle.
3. **Store other models exclusively on pvl-x2.** Each cache pairs one
   Unsloth split family with the same four original Qwen files:
   [Q4](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q4-snapshots)
   in `models-qwen4-q4` (40 GiB), [Q8](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-snapshots)
   in `models-qwen4-q8` (64 GiB). Check CPU admission each time.
   No other weights, GPU runs or quota changes.
   Qwen3.8-27B remains on X2; its approved L5 copy and interrupted
   pull were removed. All six retained L5 snapshots verified.
   Bind the two approved manifests via
   `qwen4::NativeTokenizer::from_snapshots`. Set the window source limit
   to the approved family size; keep the 4 GiB direct and 32 MiB operator limits.
4. [Private scheduler](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-scheduler-composition)
   and [CPU preparation](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-cpu-preparation):
   `Prepared::from_cache` derives the split limit from approved weights.
   Source, Rayon and scheduler share one host budget. Probe one session's
   state before startup; admit again on open. `prompt_into` encodes once.
   `GreedySession` validates the selected ID **before** publication
   and retains feedback. Both 248046 and 248044 stop; only 248044
   resets PLE. Keep `run` and `serve` disabled.
5. [Cross-tile expert dispatch](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#cross-tile-expert-dispatch)
   groups before projection. Keep logical counts across dispatch windows
   and rank order within each token. No change to scratch admission.
6. [Private SDK tasks](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-task-lifecycle):
   `builtins::text::qwen4::load` prepares inside the engine load slot.
   X2 verified active cancellation, fresh retry and shutdown with an
   outstanding result. Reuse `Runtime::submit_task`, not a second driver.
7. [Framed natural stop](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#framed-natural-stop):
   the private SDK delivered 101 visible IDs and 454 bytes. Independent
   X2 Rust and llama.cpp Haswell runs matched all 27 prompt IDs, 102
   greedy decisions including 248046 and 25,328,640 FP32 logits.
8. [Retained CPU readout](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-cpu-readout):
   `TextSource::retain_readout` shares admitted packed tiles across
   sessions. Streaming remains the default. [Private SDK admission](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-readout-admission)
   passed at 3 GiB, including live pressure refusal, retry, natural stop
   and shutdown. [Full-batch prefill](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#full-batch-retained-prefill)
   yielded at 512, then matched the four IDs and 17 bytes on the 542-ID
   frame. Only 2.66 MiB remained at the largest sample, not a peak or
   concurrency guarantee. Retention reduced logical reads but increased
   physical reads in both orders.
9. [UD-Q8_K_XL](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-text-composition)
   matched Haswell through stop on all 119 decisions and 29,550,080 FP32
   logits. Use **512 KiB** authentication chunks. Q4's 256 KiB setting exceeds
   the per-file extent manifest cap on Q8 part 1. Keep the 16 MiB cap.
10. [Shared window preflight](../plans/model-execution/evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md#extent-manifest-preflight)
    now rejects that geometry before hashing weights. The [Q8 private SDK](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-private-sdk)
    retried at 512 KiB on the same runtime and passed pressure refusal,
    cancellation, framed stop and shutdown.
11. [Compact Q8 retention](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-compact-retained-readout):
    exact packed weights and scales under original leases saved 64.7 MiB.
    The previously refused 256-slot session ran at 3 GiB and matched all
    119 Haswell readouts through stop; all charges released. No wider fit
    or timing claim. Streaming remains default.
12. [Native Q8 conversation](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-q8-conversation):
    original high-effort text history through the private SDK matched
    llama.cpp on 57 prompt IDs and 119 output bytes through stop. Two
    short requests overlapped at 3 GiB with separate 2,048-slot roots;
    release returned reservations to baseline.
13. [Concurrent Q8 at 2K](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#concurrent-2k-q8-conversations):
    two occupied histories fit under 3 GiB with correct answers, natural
    stops and release. ~34 min to first token is not interactive readiness.
14. [Private Q8 answer projection](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-answer-only-q8):
    stream and terminal expose only the answer and keep the original
    completion count. [Reasoning usage and replay](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#reasoning-usage-and-replay)
    carry that count through native and HTTP results; only the answer is
    stored. Next: broader quality, fit and interactive latency.

### Dynamic FP8 CPU

The [Surogate control](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-replay-and-recovery--16-dec)
uses the existing L5 SafeTensors Base derivative, not GGUF chat.
`CpuSource::bind_dynamic_fp8` binds the actual single-file digest.
`LayerMath::dynamic_fp8_diagnostic` composes shared Torch CPU operators;
`StateBridge` checks cancellation through publication. Rewind and replay
passed with the original `TaskCoordinator`. Preserve GGUF arithmetic.

[Longer replay](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-context-and-state-fit--16-dec):
132 and 1,029 prompt IDs, 185 and 1,156 consumed. All 332,997,120
logits and 924 sampled domains matched. Cancellation, rewind and retry
passed. `StateBridge::diagnostic_state_bytes` predicts the encoded
payload. Only the private dynamic FP8 diagnostic now allows up to
9,216 positions and 256 MiB of encoded state. These are policy limits,
not host admission. The original budget and lease lifetimes still apply.

[Host admission](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#host-admission--16-dec)
charges complete drafts and scratch to the original `SourceWeights` host.
The root charge follows surviving domain slices; output has its own
lease. Pressure, cancellation, restore, retry and release passed. KV fit
and recovery on one layer now include pressure and cancelled publication
at 6,143, exact retry and clean release at 7,116.
[Independent Standard](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#independent-standard-replay--16-dec)
and [4K](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#independent-4k-replay--17-dec)
matched ordered PyTorch through EOS, including all 42 state domains at
each sampled frontier. Preserve ordered FP8 dots, Base tokenization and
the separate `bmm` control. No public registration.
[Shared ordered attention](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-cpu-attention--20-dec)
cut the 2,053-ID layer diagnostic from 29.15 to 9.62 s. The first full-model
attempt left no usable state.
[Segmented 8K replay](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#segmented-8k-replay--22-dec)
matched all 26,321,920 logits, 106 greedy decisions and all 42 domains
at ten frontiers through 8,293 consumed IDs. Each side resumed only
its own state. PyTorch compiled the ordered W8 dot; the original eager
control also matched across 8,192 for eight decisions. Rust preserved
the root under pressure and cancellation, retried exactly and released
all charges under 2 GiB.
[Overlapping drafts](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#overlapping-8k-drafts--22-dec)
fit at 7,824 + 8,064, not 8,064 + 8,064. Releasing the last prior-state
slice allowed exact retry.
[Three additional excerpts](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#additional-bf16-samples--22-dec)
gave 1.37% higher perplexity than the original BF16 control. Not a
quality gate.

[Private SDK completion](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-sdk-completion--22-dec):
`private_fp8_completion` uses the private SDK loader and real worker.
Pass the checkpoint-rendered prompt verbatim; native
chat is not interchangeable. A generated chat delimiter counts but
decodes to no bytes. Model-config EOS is neither counted nor fed back.
Host refusal, active cancellation, retry, shutdown and release passed.
No public FP8 registration.

[SDK workloads](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-sdk-workloads--23-dec):
one 1,005-ID input and two 122-ID inputs each matched ordered PyTorch
through the 12-token limit. The shorter requests also matched their
isolated results when interleaved on one worker under 4 GiB. Both
had consumed feedback before cancellation. The survivor finished
unchanged; shutdown restored the original host baseline. This did
not exercise simultaneous drafts.

[SDK host pressure](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#sdk-host-pressure--23-dec):
on four and eight cores, the host denied tokenizer construction and
request submission in separate checks. Both rolled back. With two
requests active, the shorter one committed 18 prompt IDs, then failed
at first readout with no output. The survivor matched its isolated
stream. Retrying after it finished returned `Paris\n` without releasing
the pressure lease. These are controlled refusals under 4 GiB, not
a minimum SDK budget.

[Cold SDK fit](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#cold-sdk-fit--23-dec):
without a pressure lease, 2 GiB admitted the two 122-ID inputs on
four cores and, separately, the 1,005-ID input. Eight cores originally
refused at 2 GiB and passed at 2,112 MiB. Halving Rayon did not
shrink the regex pool inventory.

[Eight-core SDK fit](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#eight-core-sdk-fit--23-dec):
the approved Split saves only the match boundaries. Pricing that
history once instead of at each branch removed 128,000,000 reserved
bytes without changing regex pools or the branch stack. At 2 GiB
the pair passed on eight cores, including cancellation and release.
At 1,920 MiB the constructor initially refused and rolled back.
After the reverse cache correction below, the pair and cancellation
also passed at 1,920 MiB. Not RSS.

[Mixed-length SDK requests](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#mixed-length-sdk-requests--23-dec):
under 2 GiB on four cores, the 122-ID request finished after only
134 of the 1,005 prompt IDs had committed. Both matched isolated
streams. In a separate run the longer prefill was cancelled at 124
commits. The short stream still matched, and both shutdowns restored
the host baseline.

[Full-mask mixed prefill](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#full-mask-mixed-prefill--23-dec):
the same pair passed at 2 GiB on all 16 logical CPUs with four Rayon
threads. After two timeouts, removed temporary zero prefixes during
GDN restore and batched state encoding. Both streams matched through
1,149 commits in 161.72 s. Not a controlled speed comparison. Direct
cancellation and an HTTP disconnect before the first output each
preserved the short result. A queued Paris request advanced before
the short stream finished. All three runs restored the host baseline.

[CPU product eligibility](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#cpu-product-eligibility--23-dec):
the managed snapshot resolves, but ordinary CPU preparation expects
GGUF. Run and serve both refused the SafeTensors layout. Even with
an eligible GGUF listed first, serve opened neither payload and
bound no listener. Do not add this derivative to the original Qwen
GPU inventory.

[Model-owned session](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#model-owned-session--23-dec):
`reference::DynamicFp8Session` advances one input per turn using
the committed frontier. Cancellation preserved the root and feedback
for exact retry. The private worker passed raw completion, mixed
lengths, prefill cancellation, pressure and release.

[Verified CPU preparation](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#verified-cpu-preparation--23-dec):
Linux `builtins::text::dynamic_fp8::prepare` takes a held lease and
an independent approved manifest digest. Only the exact role-bound
weight, config and tokenizer files qualify. The tokenizer checks
the Base stop against the bound text config. Early and late failure
restored reservations.

[Private worker startup](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-worker-startup--23-dec):
`builtins::text::dynamic_fp8::load` takes the caller's alias, cache,
approved digest, `TextConfig` and cancellation flag. One sequential
worker, no public selector. Pre-cancellation, excess active slots and
a 9,217-position request left the runtime unconfigured. Same-runtime
retry returned `Paris\n`. Pressure, overlapping feedback, mixed-length
requests and shutdown passed. Only tests call this entry point.

[Private loopback completions](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-loopback-completions--23-dec):
the same runtime's SDK server returned both short controls as JSON
and streamed events with matching usage and stops. Chat refused
before execution. A disconnect left the HTTP peer intact. Stopping
the listener cancelled its stream but preserved the direct SDK peer.
Check host release after joining the runtime, not at the last event.

[Private HTTP under load](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-http-under-load--23-dec):
the 1,005-ID stream matched all 12 outputs under 2 GiB. Separately,
one 122-ID peer survived both a first-readout error in an open stream
and a JSON 503 before streaming. Retrying the first needed only peer
retirement. The [original eight-core run](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#http-and-shared-controls)
refused the larger reservation even after pressure release.

[Large output reservations](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#large-output-reservations--23-dec):
removing unused traces and bounding ByteLevel output at 384 bytes
per ID saved 101,169,970 bytes for cap 7,680. On all 16 logical CPUs
the retry still failed after HTTP 200 despite releasing pressure.

[Base output width](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#base-output-width-and-full-mask-http--23-dec):
the authenticated Base vocabulary decodes to at most 128 bytes per
ID. Reserving for the full cap costs 64,881,664 fewer bytes. At
2 GiB on four, eight and 16 visible CPUs both refusal paths and
recovery passed. JSON and SSE returned `Paris\n` (19 + 3), not 7,680
generated tokens. Observations remain limited to 512. All three runs
restored the host baseline.

[Sustained HTTP output](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#sustained-http-output--23-dec):
eight cores, 2 GiB. Ordinary JSON and SSE matched the observed
128-token SDK result. A short peer finished while the stream made
progress. With two longer streams, disconnecting one after 32
matching deltas left the other identical to isolated JSON (576
output tokens by usage, 2,336 bytes, 639 commits). The model kept
repeating a heading. Ordinary responses did not expose IDs. The
576-token comparison and disconnect also passed on all 16 logical
CPUs with four Rayon threads after the Base width correction.

[Private CPU capabilities](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-cpu-capabilities--23-dec):
the SDK and `/health` reported the verified snapshot, native CPU,
all 24 layers and the source lease. Model list and detail agreed
on the 2,048 / 6 limits. Chat, Responses, conversation token
counting and realtime refused before scheduling. The same listener
still served both raw controls.

[Raw continuations](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#raw-continuations--23-dec):
four whitepaper and four Rust prefixes, 64 output tokens each.
[Extending the input from 64 to 192 IDs](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-raw-context--23-dec)
did not change the initial match with the source at any boundary.
FP8 repeated more in prose and less in Rust; BF16 did the reverse.
Both still repeated a heading and Rust fields. In one Rust output,
neither repeated a four-token sequence but both echoed 58 consecutive
IDs from the added context. Overlap alone cannot establish quality.

[Paired record retrieval](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#paired-record-retrieval--23-dec):
both models answered all eight register and Rust queries correctly
before and after changing the requested code. Their answers stayed
correct when a different row changed or the names reversed. Only
15 of 32 full continuations matched. Both sometimes repeated the
correct sentence.

[Retrieval under load](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#retrieval-under-load--23-dec):
on the 12-row register, FP8 and BF16 retrieved both Cedar codes.
Only A matched across models for all 64 tokens. With
[32 rows](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#32-row-retrieval-under-load--23-dec),
both retrieved the original and changed codes and followed Cedar
from row 3 to 16. BF16 later invented an Oak record, outside the
scored field. At both lengths, each FP8 stream on one 2 GiB worker
matched its isolated IDs, text, usage and finish. The overlap test
drains both queues together. Draining one first hit backpressure.

[Mixed SDK queue](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#mixed-sdk-queue--23-dec):
two active requests progressed with two waiting. Overflow returned
`429 queue_full`. Both waiting requests and the retry finished before
the 122-ID prefill ended. All five results matched controls and
shutdown restored the host baseline.

[Longer SDK histories](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-sdk-histories--23-dec):
at 2 GiB and four Rayon threads, both 448-ID prompts matched their
isolated 64-token outputs on four cores. With eight CPUs visible,
both reached decode but the 165 s cap interrupted all three runs.
With nine, startup fit but the next draft after 291 whitepaper
commits was 28,820 bytes over budget. The Rust request finished
unchanged and shutdown restored the baseline.
The test accepts isolated controls from a separate process.

[Reverse cache](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#split-reverse-cache-and-wider-sdk-fit--23-dec),
[VM stack](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#split-stack-and-2k-capacity--23-dec)
and [anchored Split](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#anchored-split-and-longer-sdk-context--24-dec):
retain every initialized reverse cache, allow the full million branches
and price the four forward searches as anchored character classes.
On all 16 logical CPUs, one-slot load reserves 1,383,582,286 bytes.
At 1.5 GiB, 2,496 + 64 completed. At 2 GiB the 8,128-ID input
advanced under two full K/V reservations; peers, cancellation, retry
and release passed. Not full 8K generation.

[Immutable KV append](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#immutable-host-kv-append--25-dec):
at 2 GiB, 4,032 + 64 completed in 160.84 s. All IDs, text, length
stop and 4,095 commits matched two earlier append builds. Pinned
snapshot replay across growth matched all 42 full-copy domains.
The full 8,128 + 64 request hit 165 s without a terminal result.

[Ordered CPU prefill](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-cpu-prefill--24-dec):
streamed cached GDN and simplified AVX2 widening cut the profiled
1,005 + 12 run from 140.93 to 58.00 s. Two overlapping 996-ID
retrievals matched isolation through 64 outputs each.

### Scaled GGUF

[Direct CPU plans and derived replay](../plans/model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#direct-qwen35-cpu-plan-and-execution)
are complete. `PlanOperation::GgufScaledProject` keeps authenticated
same-source operands paired and scales after the F32 reduction. Bare
weights, unsupported roles, input scales and GPU lowering
remain refused. Do not substitute W8A8, unscaled Q8_0 or a derived file
for a genuine checkpoint.

[AXERA Qwen3.5 2B NVFP4](../plans/model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#axera-qwen35-2b-nvfp4)
is verified in the X2 managed cache. All 187 scale pairs were consumed,
including the explicit NVFP4 head instead of the Q8_0 embedding. Direct
CPU state and logits matched Haswell at sampled frontiers through 8K,
then all 128 greedy decisions and vocabularies matched.
[Private CPU serving](../plans/model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#private-axera-cpu-serving)
used a pinned scratch snapshot of the approved GGUF and official sidecars.
SDK text, counts and stops matched Haswell at 1K/2K/8K/16K; the default
Zen 4 control diverged at all three shorter lengths. On A1 the
[published GGUF F8_E4M3 export](../plans/model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#published-gguf-f8_e4m3)
matched Haswell for 312 matrices, three embedding rows and every filter
channel. No scaled product or device qualification. Wider unscaled
ROCm GGUF admission does not qualify external scales.

### Other open work

Target all GGML quantizations via the existing
[format owner](../plans/pipeline-composition/FORMATS.md) and
[model execution](../plans/model-execution/TODO.md). Inspect actual
tensor encodings; model quality, source arithmetic and physical
execution are separate. Never reinterpret BF16 as a quantized model
or silently quantize it. See the X2-only acquisition scope below.

[External GGML scales](../plans/pipeline-composition/FORMATS.md#external-ggml-scales)
are bound by `SourceWeights` and paired split CPU windows. Future model
and device plans must preserve both operands; never reinterpret them
as MXFP4 or SafeTensors W8A8. Q8_1 and Q8_K are
activation partners, not missing GGML CPU weight dots. Reuse the
existing trace and model checks. Qualify physical paths separately;
performance comparisons wait for the full implementation pass.

Independent tier eviction stays parked. When resumed, measure the
remaining 8,192-token X restore, extra F uploads and earlier backing
growth against [H8g](../plans/memory-and-streaming/evidence/ROCM_DIRECT_EXPORT_VALUE_2026-12-13.md).
Preserve logical order, actual fit, Ready, reader safety and quotas.
No live SSD or new defaults.

## 5. Performance, correctness and remaining work

The [Qwen target](../plans/FULL_IMPLEMENTATION_PLAN.md#qwen-cpu-and-rocm-performance-target)
covers every prompt size and concurrency, not just C1/C8. After shared
implementation and qualification, use the [workload profiles](../../tools/serve-workloads/README.md)
as starting points, not a limit. Include intermediate and mixed lengths,
short through larger source-valid contexts and C1 through saturation.
Use real natural EOS, actual observed output, TTFT and useful throughput,
true token timing where available, explicit concurrency/cache/capacity.
Equal-output normalization is an estimate, not a measured run.
Source-real fixed-identity replay, independent reference/model quality,
HTTP usage and physical lifecycle are distinct gates. No broad
cached-vLLM, 27B retention, CUDA/Vulkan or 64K+ parity claim from H3–H8.

After the execution foundations, follow the live queue for Linux ROCm
and matched serving parity, CUDA, Vulkan, then optional compiled providers.
Keep the incomplete model, numerical, elasticity, residency, provider,
SDK/MCP, transport and platform requirements in their owners.
Retain actual failed/missing cases, not stale "next" instructions.
The local Renoir/gfx90c launch hold remains; no automatic device recovery. Public CUDA graph serving remains Native
where the measured additional graph lifetime cost was not justified.
No repeat of rejected cold-catalog left/right or loss of dormant reusable
kernel candidates.

## 6. Operational checkpoint and validation

Canonical checkout: `pvl-a1:/home/pvl/spaces/abird/src/zerogravity`.
A1 replaces L5 for all authoring, builds and local checks. Do not use
L5. This supersedes older host assignments, not the provenance of prior
measurements. X2 retains additional models and is execution-only for
authorized checks. On 29 Dec the owner authorized X2 gfx1151 testing,
BF16 optimization and the published F8 acquisition. The owner also
extended the work to original BF16 and GGUF Q8/Q4/Q2/Q1 across all
four Qwen models. Required model downloads are authorized into
**pvl-x2’s managed ZeroGravity cache only**. Preserve existing roots,
source verification, licensing and execution limits. No remote model code.
Serialize heavy work across hosts, including builds. The Renoir launch hold stands.
Existing main checkouts only; signed commits, explicit owned paths. Protect the
user-authored root README, unrelated work/index, source inputs and
other owners. No reset/clean/stash/history rewrite, new branches/
worktrees, unauthorized push/deploy/tag, trust/privilege/host changes,
unapproved model downloads or other spend. Ordinary declared build dependency
acquisition follows AGENTS.md, with standard configured trust.
Transfer exact A1-authored bundles or owned overlays to execution hosts,
not source edits or upstream push as transport.

Do not assume X2 has A1 commits. Check live HEADs, ancestry,
worktrees, index, job ownership and available RAM/disk. Serialize
full-model runs on X2. Any separately authorized AMD run needs a
fresh VRAM/KFD baseline and verified release, not an old idle sample.

- **22 Dec — [CPU immutable key pages](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-immutable-key-pages--22-dec):**
  Diagnostic only. All 24 release comparisons matched full logits
  and greedy IDs. All 42 Rust domains, cancellation, stale refusal
  and retry matched. No workspace or provider claim for the prototype.
- **22 Dec — [CPU QK final-line hint](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-qk-final-line-hint--22-dec):**
  Full logits, 64 feedback IDs and all 42 Rust state domains
  matched. Cancellation, stale refusal and retry were exact.
  Scoped Clippy, release attention tests and eight real-model checks
  passed under private-network isolation. No device run.
  All 13 isolated `scripts/check.sh` phases passed on `7b161eb1`,
  including a warm `cpu` retry after the 165 s cap.
- **22 Dec — [CPU QK lookahead](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-qk-lookahead--22-dec):**
  Exact 64-step feedback, full logits, all 42 Rust domains,
  cancellation and retry. Scoped Clippy, release libraries,
  two root/checkpoint and 12 real-model checks passed.
  All 13 isolated `scripts/check.sh` phases passed across
  the initial run and unchanged-source resumes on `b3e26dab`.
  GPU feature boundaries only; no device run.
- **22 Dec — [direct CPU SiLU](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-silu-and-long-recheck--22-dec):**
  All four prompts matched prior Rust and Haswell on every
  logit and feedback ID. All 42 Rust domains, cancellation,
  stale refusal and retry matched. Scoped Clippy, library,
  checkpoint and nine real-model checks passed. CPU only.
  All 13 private-network `scripts/check.sh` phases passed
  across the initial run and unchanged-source resumes on
  `c82610c8`. GPU boundaries only; no physical device run.
- **23 Dec — `3902dd34` on L5 `main`:**
  [Sustained HTTP delivery](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#sustained-http-output--23-dec)
  passed all four managed cases, serve-enabled SDK Clippy and all 13
  isolated workspace phases. No jobs or scratch to recover. Reuse these
  results; the repeated heading did not establish retrieval quality.
- **29 Dec handoff:** A1 fast-forwarded from `a6744b12` to upstream
  `2a3c55ee` (scaled readout). All 13 isolated workspace phases passed
  on L5 for that implementation. Git sync does not transfer weights,
  build caches or host configuration. Further pushes need approval.
- **`a33849ff`:** [Grouped RMS checks](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-grouped-rms--22-dec)
  passed under private-network isolation: scoped Clippy, library,
  checkpoint, real-model and source checks. Logits, greedy IDs,
  all 42 state domains and cancellation/retry matched exactly at
  1K, 2K, 8K and Long. No full workspace, serving or GPU run.
- **Earlier immutable CPU KV checkpoint:** All 13 private-network
  workspace phases passed across the initial run and unchanged-source
  resume. Real 0.8B/2B CPU checkpoint and provider rollback checks
  passed. GPU checks were compile-only. No owned worker remains.

A missed session wake does not mean the run failed: inspect the bounded
unit and its logs before retrying.
On A1 use `nix develop -f dev.nix default`, the normal main `target/` and
`PYTHONDONTWRITEBYTECODE=1`. Follow AGENTS.md for ordinary check resources;
leave pre-push hook parallelism unrestricted. Use
`python3 -B scripts/native-gpu.py --require-private-network --`
for isolated execution. Reuse valid evidence. Batch changes and finish
the relevant real model, physical, failure and serving checks plus the
complete assembled gate before acceptance.
Record exact changed paths, results, blockers and scopes in the
owning plan; update this handoff only when the continuation boundary
changes. Summarize each verified phase and continue autonomously until
asked to stop. Keep owned jobs supervised. Documentation-only changes
do not rerun unchanged model/GPU qualification.

## 7. Continuing from another session

Work on `pvl-a1` main only. Follow [Start here](#1-start-here) and the
[live execution checklist](../plans/model-execution/TODO.md#execution-foundations).

**Execution priority.** Apply [fast-path composition](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md#fast-path-composition)
to existing and new consumers. Follow [implementation-first batching](../../AGENTS.md#production-code-and-qualification-support):
start with the fastest matched peer, inspect its winning path and target the
largest absolute loss. Self-comparisons are diagnostic. Implement a substantial
series before one combined validation run. No one- or two-change benchmarks
unless specifically requested or assigned a single implementation. Re-rank
after the batch. No independent performance fork without explicit user opt-out.
Keep work on the main agent; no new subagents or unattended long sweeps.

**[GGUF HIP](CURRENT_BASELINE.md#qwen38-27b-rocm).** The [shared matrix batch](../plans/model-execution/TODO.md#execution-foundations)
still trails llama.cpp. [27B Q8](CURRENT_BASELINE.md#qwen38-27b-hip-extended-histories)
16K +32: 246.40 vs 50.16 s; 190.65 s excess before first text, up from
79.12 s excess at 8K. Same reply as llama.cpp at 16K, not 8K. At 2K,
[routed Q8/Q4](CURRENT_BASELINE.md#qwen4-35b-a3b-rocm) lost 26.78 / 23.26 s
vs 19.02 / 12.20 s on dense Q8/Q4. Prioritize prefill and the
remaining host handoffs. vLLM is a separate BF16 comparison: inspect its
selected linear backend, prepared weights and batch scheduling there.
Do not restart the interrupted profiling sweep.

**X2 testing — 31 Dec user direction.** Use the available host and GPU
capacity after live headroom and admission. The earlier 4 GiB window
check and 165 s process deadline are not X2 test limits. Run whole
requests on the public server with adequate response and client deadlines.
Keep constrained checks for actual fit and refusal contracts, not as the
performance baseline. Serialize heavy work; preserve isolation and follow
[active supervision](../../AGENTS.md#execution-cadence) through retirement:
20 minutes maximum between checks, 10 for X2 or profiling. Inspect remote
logs and resource use, not just the local wrapper. Avoid unbounded log
sinks and waits: rocprofv3 repeated SIGINT during shutdown even with
`--disable-signal-handlers true`. Leave other owners and managed weights alone.

**Stage 3 pickup — 31 Dec.** The [matrix](../plans/model-execution/TODO.md#qwen-execution-matrix)
counts 40/40 executing, including five [hybrid Qwen4 ROCm sessions](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-token-addressing-and-gdn-coefficients),
with public [X2 `run` and `serve`](../plans/serving-and-speculation/TODO.md#serving-and-speculation)
on all 40 specific source/backend pairs, including all 13 previously
private pairs. Ship ordinary SDK, CLI and HTTP routes
with each implementation; do not defer user-facing integration. This is
not full quality, concurrency, context or performance coverage.
Keep the [27B snapshots](../plans/memory-and-streaming/TODO.md#memory-and-streaming)
for [offline cached serving](../../docs/OPENAI.md#cached-27b-q4-and-q8-on-linux-cpu-and-rocm)
and the verified-window controls. Each new push needs authorization.

1. **Compare completed public requests.** Keep
   budgets and exact sources separate. Use `--offline` with the shared
   [GGUF loader](../../docs/CLI.md#running-gguf-on-linux-cpu-and-rocm).
   Both small sizes served 16K+ on all six GGUFs on CPU and gfx1151.
   [Public interleaving](../plans/serving-and-speculation/TODO.md#serving-and-speculation)
   passed at 4 GiB on indexed CPU 0.8B, 2B and 27B and Qwen4 Q4 ROCm.
   Queue pressure, peer isolation, SDK park/resume and cancellation covered
   the smaller CPU originals. With resident weights (4/6 GiB host), both
   also paired CPU decode in a mixed wave including 1,028+64. With one
   slot and 6 GiB both served 8,193+32. Windowed execution stays
   interleaved. 27B CPU shares each projection window across up to
   eight prompt rows. HTTP 17+2 alone; 8+2 and 5+2 during
   overload and live cancellation. Separately, 16+1 survived alongside a
   replacement 5+2 after both pending and active disconnects. Keep FP8
   and the two 27B BF16 CPU
   arithmetic profiles distinct. Native
   gfx1151 BF16 served 1,028+64 alongside three shorter completions and a
   live cancellation. Four active, one pending, 429 on overflow, 14 fused
   pairs and one triple. All four 27B GGUFs separately paired ready
   decode rows on gfx1151 via `--cohort-width 4`; no waiting or joined
   prompts. Direct checks at widths 2/4/8 include unequal histories,
   shared prior reads, pressure, stale packets and interrupted submission.
2. Keep [all five X2 Qwen4 sources](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#original-and-split-cpu-execution)
   under `models-qwen4-{original,q4,q8,low}` (128/40/64/64 GiB).
   No new pull, quota change or managed cleanup.
   Retain the [projected session comparison](../../crates/zerogravity-gpu/src/resident_inference/portable_qualification/window_projection.rs).
   All five passed 5+1 and eight more state-only tokens with HIP forward
   arithmetic, including n-gram rows, GDN coefficients and PLE addition.
   The host coordinates sources, intermediate transfers and publication.
   [Scheduled HIP](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-private-scheduled-hip-delivery)
   passed two live roots, cancellation, retry, pressure, private HTTP and
   shutdown on all five. Exclusive HIP turns take up to 128 prompt positions
   with resident weights, 32 with streaming, eight for concurrent slots.
   Physical rows still require workspace admission. Adjacent
   resident expert chains sharing pages use per-input matrix starts;
   gate/up stay on device through down projection.
   For ` 1 `, [independent controls](../plans/serving-and-speculation/TODO.md#serving-and-speculation)
   attribute the Q4 digit difference to GGML versus Reference arithmetic.
   Both Qwen4 IQ files matched Haswell on 5+2 CPU GGML; HIP matched
   CPU Reference separately. Original BF16 HIP restart at 19 matched
   uninterrupted Reference CPU including cancellation and feedback to 21.
   [Q4 pressure](../plans/serving-and-speculation/TODO.md#serving-and-speculation)
   at 32K capacity (8 GiB device): two active plus one pending, 429,
   pending replacement before another commit, live disconnect, 33+2
   and 5+2. CPU Q4 served 641+2 and 5+2 through both disconnects and
   1,046+2 alone.
   Preserve physical publication fences, quarantine and bitwise checks.
   No CPU fallback.
3. Q8 layer 3 matched CPU masks and pooled state through 2,060 rows,
   including a cutoff tie and rollback. Inputs were embedding rows, not
   trunk activations. Mapped attention matched compact and preserved
   lane CPU oracles at 32,768 with interior gaps. Synthetic pooled keys
   exercised the 4,097- and 8,192-group rankings. [Q4 full-trunk
   continuation](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q4-sparse-hip-continuation)
   matched independent CPU Reference and HIP state at 2,051 engineering
   positions. HIP used only its own checkpoints across 22 processes.
   Rolled back an alternate fourth group member and matched all state
   and logits at 2,052 and 2,053. Separately, [one HTTP request](../plans/serving-and-speculation/TODO.md#serving-and-speculation)
   completed 2,082+8 in 1,722.90 s with per-turn weight streaming. With
   [shared HIP placement](CURRENT_BASELINE.md#hip-window-weight-placement)
   the same request returned identical text in 367.11 s. 34.24 GiB
   weight leases, 36.04 GiB sampled peak, no streamed matrices. Still
   host-coordinated. Batched recurrence and dense attention reproduced
   CPU state through 2,051 in one HIP prefill process and both sparse
   decisions. [Mapped expert and attention batches](CURRENT_BASELINE.md#qwen4-35b-a3b-rocm)
   cut Q4 C1 1K/2K +32 from 96/257 to 46/79 s. Wider resident turns,
   chained mixing, tiled half projections and batched lookup operations
   reached 17/26 s. Same replies as llama.cpp HIP (1.77/2.56 s).
   At 2K, post-first fell from 473 to 135 ms/token. Q8 1K/2K +32 fell from
   206/500–510 to 20/30 s with single-flight uploads and resident half
   bands; still 9.24× llama.cpp at 2K. CPU/HIP state matched at 135 for Q4 and Q8.
   Re-rank the largest current losses before selecting work. Reduce host
   round trips between projections, transforms and state banks through
   shared prepared execution; preserve rollback on each private root.
   [Matched large GGUF](CURRENT_BASELINE.md#large-gguf-serving-on-x2):
   all 16 CPU/HIP paths measured at C1 1K/2K +32. Only 27B CPU Q8 led,
   in both storage-bound orders with matching replies. CPU Qwen4 shared
   dense and routed placement cut elapsed on every GGUF. [IQ1 CPU](CURRENT_BASELINE.md#iq1-cpu-concurrency-and-longer-histories)
   completed C1 8K/16K +64 and every C1–C8 width at 1K +32. Still slower
   throughout. Investigate 19–22 s P95 stream gaps from C6, where long
   prompt turns interleave with decode. HIP still transfers intermediates.
   For Qwen4 use the raw user body, not literal chat markers; the two raw
   endpoints treat those differently. Longer sessions and concurrency
   through saturation remain open.

**Other live work.**
Reuse verified data-only bundles in X2’s managed cache: `qwen3.8-27b-gguf-unsloth-hf-bundle-4af51b35`
for 27B IQ1/IQ2, `one08-mj` and `one2b-mj` for Q1_0/IQ1_M, `low08-ud` and
`low2b-ud` for the tested Q2 mixes. Don't infer general accuracy from
backend agreement. Separate the public CPU arithmetic from ReferenceV1
when checking the weak one-bit answers against independent implementations.
[27B IQ1](CURRENT_BASELINE.md#qwen38-27b-iq1-extended-histories) served
8K/16K +32 on CPU and HIP. [27B Q4/Q8 CPU](CURRENT_BASELINE.md#qwen38-27b-windowed-cpu-extended-histories)
served both lengths, with heavy storage reads. The user stopped the long
CPU run during the Q8 16K control. Do not resume that sweep.
[Tiled FP32 attention](CURRENT_BASELINE.md#hip-dense-attention-tiles)
cut HIP 16K first text from 1,164–1,165 to 450–453 s. All four 27B
GGUFs served both lengths on HIP; still behind llama.cpp. [Indexed CPU](CURRENT_BASELINE.md#indexed-cpu-readout-and-peer-prefill)
readout and resident peer prompt reuse cut 16K C1 and 1K C2 latency
on both small models. C1 still trails [fresh vLLM](CURRENT_BASELINE.md#extended-original-bf16-cpu-serving).
Use the existing [CPU worker](../../crates/zerogravity/src/builtins/text/original_cpu.rs).
At 27B keep the [two numerical profiles](../plans/model-execution/TODO.md#execution-foundations)
separate. Dynamic Torch CPU attention supports 1–32,768 positions subject
to admission; the recorder remains bounded to 64. HF inputs `11, 353`
are not natural feedback beginning `11, 220, 16, 24, 24`. Two full CPU
prompt windows, terminal row and one feedback passed against HF AVX2.
Longer contexts and eligibility remain open. No full-shard copies on X2.
Reuse packed HIP tiles, ordered rows through 32,768 and the 16,640-state
comparison. Use `ZEROGRAVITY_TEST_GGUF_REFERENCE=emit` for the CPU pass,
then supply the resulting reference digest for the same file and capacity
on HIP if both full traversals cannot fit one worker deadline.
Keep semantics in model crates and common work in the lowest shared owner.
No model-name selectors, duplicate kernels, per-cell fixtures or evidence
infrastructure.
Batch related changes and validate actual behavior, state and lifetimes.
The implementation pass covered all selected pairs, including real
mixed serving, numerical controls and physical failure checks. Compare
[matched workloads](../plans/FULL_IMPLEMENTATION_PLAN.md#qwen-cpu-and-rocm-performance-target)
now. X2 llama.cpp 1.1.1 `1579b02` has distinct CPU and HIP servers.
[0.8B Q4_K_M](CURRENT_BASELINE.md#same-file-gguf-serving-on-x2) lost both
orders at 1K + 64 across C1–C8 on CPU and gfx1151, and at 2K + 64 C1.
The 128-cap CPU runs stopped at different lengths. Keep those out of
matched comparisons. Both backends also trailed on 0.8B Q8 and 2B Q4
and [2B Q8](CURRENT_BASELINE.md#follow-up-same-file-serving) at C1. [HIP row reuse](CURRENT_BASELINE.md#hip-prompt-row-reuse) and
[CPU prompt reuse](CURRENT_BASELINE.md#cpu-ggml-prompt-reuse) improved
elapsed time vs `8ce88f2a` in both orders on eight cases per backend,
not matched wins against llama.cpp. [Sixteen-reader CPU Q8_0 and HIP
convolution, rotary and finite-check tiles](CURRENT_BASELINE.md#cpu-q8-and-hip-ordered-tiles)
cut elapsed time again vs `c56a7e84`, including 8K and four concurrent
requests. No consistent decode gain in that batch. Verify placement at launch.
[Two-bit](CURRENT_BASELINE.md#two-bit-same-file-serving) and [one-bit](CURRENT_BASELINE.md#one-bit-same-file-serving)
1K/2K +64 C1 comparisons also lost in both orders. [CPU IQ2 and Q2_K](CURRENT_BASELINE.md#cpu-two-bit-prompt-readers)
then cut elapsed time 9.6–44.8% vs `67751f80`; [HIP producer checks,
Q8 sharing and causal attention](CURRENT_BASELINE.md#packed-hip-producers-and-causal-attention)
cut 14.5–32.8% at the original 16-row tile width. Identical replies,
eight cases each. [32-row HIP](CURRENT_BASELINE.md#hip-32-position-prefill)
cut another 2.9–18.3% vs 16 rows. [CPU Q1_0](CURRENT_BASELINE.md#cpu-one-bit-and-vector-readout)
then beat llama.cpp on elapsed in both orders at 2B 1K/2K and 0.8B 2K.
0.8B 1K split. Post-first still slower. No quality claim.
The locked nixpkgs CPU vLLM 0.24.0 has CPU kernels but no `+cpu` version
suffix. Use the platform plugin entry point to select its own
`vllm.platforms.cpu.CpuPlatform`. [Original 0.8B and 2B](CURRENT_BASELINE.md#original-bf16-cpu-serving-on-x2)
lost C1 1K/2K +64 even after reader and recurrent bank reuse reduced
elapsed time 7.5–11.4%. Use a fresh process per wave after the matched
32+8 warmup. Both vLLM stream orders matched finite-logprob controls.
Repeated requests after long prompts can produce NaN and repeated `!`;
exclude them. No sustained result. Installed vLLM ROCm does not register
the original Qwen4 architecture.
Do not substitute Exp or count unavailable comparisons as wins.

- GPU feature checks do not establish physical execution. The prior
  push through `c381ea47` did not authorize further pushes.
- Reuse [private AXERA delivery](#scaled-gguf), including the 4 GiB host
  pressure, cancellation, retry and HTTP checks. The bounded upstream
  quality comparison (+4.71% perplexity vs Q8_0 on one excerpt) is not
  general quality acceptance. No need to recover the scratch import.
- [Qwen4 Q8 CPU](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-independent-sparse-sessions)
  now matches complete independent state and logits across the cutoff.
  Retain the 512 × 4, 35, 1 GGML schedule.
- The F8 export has no model metadata. Use the A1 managed snapshot, not a new
  download; the by-name projection warned about a cache file length limit.
- Retain [original BF16 comparisons](CURRENT_BASELINE.md#unpadded-decode)
  for later loss investigation, not as a benchmark queue.
  [Both small models](CURRENT_BASELINE.md#four-model-comparison-scope)
  measured through 16K at C1 and C8. At C8, 0.8B led on all five
  length-comparable cells. Both Long waves lost on first text; 2B
  missed the length guard. The comparator now accepts a matched
  `--warmup-max-tokens 8` without shortening measured requests. All
  13 isolated gate phases passed with the comparator change, resuming
  at `cpu-product` and `native-ui` after the time limit.
  At 1K, 27B trailed by 3.9% at C1 and 2.4% at C8. For C8,
  optimized vLLM `--max-num-batched-tokens 4096` fit
  under 165 s with cached graphs; the default 8,192 did not. At C1,
  27B trailed by 4.9% at Standard:128 and 16.7% at 8K:64. First text
  accounts for both deficits. Native also completed 8K:128; vLLM did
  not fit the process limit. Do not treat partial streams as results.
  Standard C8 trailed by 4.1% at cap 64. At 16K:32 native completed;
  vLLM hit readiness timeout. These times precede the wider 256-row
  plan. Its direct 27B state/logit/rollback checks passed against R128;
  qualify ordinary delivery in the next combined serving checks.
- Qwen4 Q4/Q8 completed the same 512:8 case on private CPU. All five
  families passed short CPU replay and SDK generation. Longer prompts,
  independent original BF16 comparisons and matched providers remain open.
  Use the [X2 original SafeTensors](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-original-safetensors),
  not Qwen4Exp.
- The forced 2B 4+2 prefill replay reproduced request 7’s third-token
  change with full-width decode. Auto state first differed between
  960 and 1,024 only on requests switching width. Preserve explicit
  `--projection-arithmetic reference64` as a control; do not silently
  switch arithmetic.
  On X2 use the installed Nix glibc 2.44 interpreter and library path on
  a scratch release copy. Direct loader invocation breaks cold HIPRTC
  child re-exec. Do not change the host or primary Cargo output.

**P1 — private FP8 CPU.** The last FP8 implementation, `b6879fcd`, passed all
13 isolated workspace phases. Signed follow-ups `6903b75c` and `699cddb5`
record concurrent delivery and the BF16 comparison. No job to resume.

- At 2 GiB the SDK delivered 2K/4K/8K in 36.57/71.67/155.45 s.
  The profiled 8K run timed out. The [segmented numerical replay](../plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#segmented-8k-replay--22-dec)
  used a different input. Two 1,984 + 64 requests matched isolation
  in 140.28 s with serial, interleaved turns. No latency guarantee.
- On the 4K FP8 history, BF16 agreed on 61/64 decisions, including
  the final 53. Neither model missed a stop. This does not establish
  general quality or eligibility for ordinary FP8 `run` or `serve`.

**P2 — CPU checks complete in scope.** [Qwen4 Q8](../plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-independent-sparse-sessions)
matched independent Haswell state through 2,084, including a process
restart with three unpooled keys at 2,083.
[Unsloth 2B Q8_0](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#unsloth-2b-q8_0-at-8k-and-16k)
matched every logit and decision at 8K and 16K. The [fresh GDN comparison](../plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#fresh-8k-gdn-comparison)
supersedes recovery of the October IDs, not the historical findings.
The [scaled GGUF check](#scaled-gguf) used a genuine checkpoint on X2.

No blocked P2 input to recover. Do not repeat archive searches, downloads
or completed SDK runs. Use the [plan queue](../plans/TODO.md#active) for
wider work. GGUF CPU tuning and compact key pages remain parked.

Preserve raw Base semantics, ordered W8A8 and the original host ledger.
Use the root dev shell and `scripts/native-gpu.py --require-private-network`.
Keep A1's 165 s bound on local qualification phases, not on X2 requests.
Give the workspace gate exclusive use of debug outputs. Sign verified changes locally. No unapproved weights or
hardware, route changes, pushes, deploys or privilege changes.

Continue autonomously across signed checkpoints: implementation first,
then matched CPU/ROCm campaigns, then the remaining roadmap. Parallelize
independent light work with subagents under [AGENTS.md](../../AGENTS.md).
One supervisor serializes all heavy jobs across hosts. A checkpoint is
not completion. No further push grant.

This handoff is a compact continuation, not a new grant of authority.
Original pre-rewrite history already had documented missing records;
the consolidation preserves every retired tracked text at its exact
Git reference, not a claim to recover material previously lost.
