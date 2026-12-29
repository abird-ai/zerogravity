# CPU / ROCm (HIP) / CUDA / Vulkan optimization reuse

Owner directive,23Oct: Vulkan reaches CUDA parity; AMD uses ROCm/HIP.
Live source/tests/results outrank this implementation map. No backend parity
or new model qualification is established by this document.

## Reusable optimizations by backend

Read alongside the [kernel and measurement inventory](../../../docs/KERNELS.md)
and [format matrix](../pipeline-composition/FORMATS.md). The inventory owns
the evidence level. This list tracks **what to share and where it stops**.
Named implementations apply only to their own source, profile and shape.
**†** diagnostic or dormant; **→** next transfer, not enabled; **—** no
corresponding implementation identified. “Staged” means the shared CubeCL
path, not native execution or proof of full-model parity.

### Inputs, projections and arithmetic

| Reuse unit | CPU | ROCm / HIP | CUDA | Vulkan |
|---|---|---|---|---|
| Authenticated backing, tied head, bounded gathers | Direct and split windows; grouped PLE reads† | Resident aliases, BF16 staging† | Resident aliases, streamed BF16 | Staged backing; → qualify binding-sized windows |
| Pack once per immutable input | Direct + windowed siblings, including suffixes; one live pack | Adjacent packed or word siblings, no mixing | Fused blocks shared in serial and request-batch schedules | Staged blocks shared across adjacent projections |
| Share weight loads across positions | Stripes across GGUF and original float rows; 16/8/4-row AVX2, 4/2-row float, exact tails | 16/8/4/2 positions, up to four columns per packed dot | GGUF request batches and causal rows†; → explicit weight reuse | → subgroup-appropriate stripes after serial parity |
| Signed codes, sums, minima, high bits, IQ grids, ternary, FP4 | 24 unscaled GGML types, portable + selected SIMD | 24 native packed, prefill and decode | Staged Q4_0/1, Q8_0, Q6_K; Q4_K/Q5_K†; → native mixed K | Same four and Q4_K/Q5_K†; → subgroup integer dots |
| External scales and dynamic FP8 | Dense/routed post-dot scales; separate W8A8† | → bind scale pair before dispatch | → same | → same |
| Group projections preserving observed role order | QKV, full K/V and index keys with cropped queries, GDN, gate/up; routed pairs† | Packed inputs, grouped BF16 outputs | Segmented/grouped BF16 projections | Shared input, separate matrix factors |
| BF16 matrix transport and fragments | Ordered widening/casts† | WMMA, full-width tiles, rocBLAS | MMA, warp fragment reuse, K staging, cuBLAS | Transport/row candidates†; → full-K output tiling |
| Norm, residual, activation and finite-check fusion | Parallel rows, vector SiLU, grouped RMS | Producer checks, fused RMS/pack, compact gate | Packed BF16 inputs, compact FFN, staged checks | Staged checks; → fuse only with equivalent diagnostics |

### Prompt, state and readout

| Reuse unit | CPU | ROCm / HIP | CUDA | Vulkan |
|---|---|---|---|---|
| Separate logical reduction from physical tile and publication | Shared GGML microbatch; bounded layer span and projection slab; indexed BF16 and W8A8 prompt windows with one commit per turn† | ReferenceV1 causal spans, serial tails | BF16 ordered/ragged prefill; GGUF 8/4/2-row bindings† → verify | Serial GGUF; host plan† → qualify staged bindings |
| Skip dead outputs, never state | Last writer from layer effects; KV-only prefix, terminal tiles, shared-KV tail elision† | State prefix, terminal readout | State prefix and optional readout | Staged prefix; → verify final-row crop |
| Position tables and rotary pairs | Shared phases, partial rotation | Shared tables, direct partial RoPE | Batched positions, tables | Staged RoPE |
| Compact or paged KV, no dense rebuild | Immutable slabs, validation on retention | Direct QK/PV, private append, paged reads | Paged reads; optional attention providers | Staged; → exact-page readers |
| Group heads, then neighboring causal queries | Shared key blocks and value panels | Grouped heads; → adjacent-query panels | Grouped heads; → adjacent-query panels | → grouped heads first |
| Ordered scores, mask, softmax and PV | In-place scores, 8/32-lane reductions | Ordered exp/sum, padded PV | Staged GGUF; distinct BF16 kernels | Staged; → verify FP64 and mask/padding behavior |
| Sparse selection, sliding and shared KV | QSA, absolute mask lanes, cutoff ties† | Sliding primitives†; → QSA | Sliding primitives†; → QSA | Sliding primitives†; → QSA |
| Conv history, coefficients, recurrent update and gate | Parallel Conv4, sequential per-head recurrence | Register columns, fused checks; BF16 chunk solve | Packed/segmented GDN, private-lane schedules | Staged; → fused columns with ordered decay |
| Expert grouping, scale indexing, early row retirement | Cross-tile dispatch and rank-order combine† | → grouped resident hits and bounded misses | → grouped projection with lane-local rank | → bounded gathers and scatter |
| Vocabulary projection, greedy tie and feedback | Full logits; retained output tiles† | Batched independent winners | Batched winners, token feedback | Staged winner; → verify feedback |

### Lifetime and submission

| Reuse unit | CPU | ROCm / HIP | CUDA | Vulkan |
|---|---|---|---|---|
| Cold bindings, layout, aliases, live-interval reuse | Borrowed views, bounded scratch | Resident bindings, prompt slab coloring, static source hashes | Prepared images/functions, bindings, views | Staged bindings; → price retained pipelines and range limits |
| Private updates and state transport | Tentative frontier, rollback, independent sessions | Private banks, grouped copies, paged append | Independent lane state, gather/scatter, control uploads | Staged copies; → grouped transport |
| Prefix retention and tiering | Session snapshots; not a GPU prefix cache | Shared pages, private tails, RAM/SSD spill/promotion | Prefix reuse; → qualify tiers | → shared pages after state parity |
| Coalesce compatible work | Rayon rows/heads, per-expert counts | Chunk prefill and decode cohorts | Compatible cohorts, GGUF graph replay | → batch only after single-request qualification |
| Admission, cancellation, completion | Host budget, poll between tiles, discard proposal | Physical queue, leases, completion/quarantine | Same; graph pins, replay identity | Same physical budget as HIP on one PCI GPU; retain through fence |

### Composition rules

- **[Model → operation](../../../docs/KERNELS.md#adding-a-model).** Bind authenticated roles, axes, scales, state
  effects and requested outputs once. Never key a reusable optimization on
  a model name, a file mix such as Q4_K_M or a particular benchmark case.
- **Source → window.** [Authenticated row visits](../../../crates/zerogravity-artifacts/src/source_weights/tensor_window.rs)
  cover original matrices and sealed GGUF projections. Keep scale pairs
  intact. Recycle only after a synchronous visit; asynchronous upload
  retains the window. Share [little-endian finite checks](../../../crates/zerogravity-core/src/encoding.rs)
  across host consumers, not device completion status.
- **Operation → numerical contract.** [ActivationRow](../../../crates/zerogravity-core/src/numerics.rs)
  describes codec and width, not data identity. [CPU tiles](../../../crates/zerogravity-cpu/src/source/batch.rs)
  borrow the same rows; [resident bindings](../../../crates/zerogravity-gpu/src/resident_program.rs)
  also require the same SSA operands, compatible producer and live scratch.
  Keep scales, composites, finite/status outputs and reductions per matrix.
  Distinguish GGML logical groups, ReferenceV1 and BF16 chunk arithmetic.
- **[Resident projections](../../../crates/zerogravity-gpu/src/resident_program/projection.rs).**
  Bind each schedule independently. Consecutive projections can share
  parameters, codes and a block certificate only for the same SSA input,
  codec, width and physical encoding. Any other operation ends the run.
  Recompute [composites](../../../crates/zerogravity-gpu/src/quantization/activation.rs)
  and certify each consumer. The [word-per-code launch](../../../crates/zerogravity-gpu/src/quantization/gemv.rs)
  now uses the same kernels for single and independent batched inputs.
  Affine K batches are [diagnostic only](../../../crates/zerogravity-gpu/src/quantization/batch_qualification.rs);
  they require signed Q8_K, not the CUDA GGML Q8_1 partner. No shared
  buffers across devices or new model routes.
  See [host checks and outstanding device qualification](TODO.md#cross-backend-optimization-reuse).
- **State → output demand.** [CausalTail](../../../crates/zerogravity-core/src/optimization.rs)
  keeps all rows through the last persistent write. Apply the requested
  suffix only to its independent consumers. Include recurrent, lookup and
  index history. A row crop is not permission to omit an append, tap,
  status check on live work or completion. CPU use does not change recorded
  plans or grant device execution.
- **Program → workspace.** [Resident loaders](../../../crates/zerogravity-gpu/src/resident_inference.rs)
  start without optional buffers or batch rights. Bind the program's state
  budget or the validated preflight, with the loader's actual accesses,
  leases and cohort storage. Compiling in cuBLAS does not grant a cohort.
- **Schedule → lowerer.** [RowSchedule](../../../crates/zerogravity-gpu/src/resident_program/row_schedule.rs)
  separates independent work from position-ordered spans, rejects split
  append/read dependencies, pins readout and accounts live F32 slabs.
  [One executor](../../../crates/zerogravity-gpu/src/resident_program/prefill.rs)
  binds packed HIP and the [CUDA diagnostic](../../../tools/gpu-qualify/README.md#cuda-gguf-prompt-comparison).
  Both alternate two private banks and hand off only the terminal row.
  Packed dots borrow factor slots for status. [Word dots](../../../crates/zerogravity-gpu/src/resident_program/word_prefill.rs)
  need both factors and flags live; charge their peaks and merge status
  before reuse. Restart packing at the serial suffix. Independent request
  batches and graph replays confer no temporal execution rights.
- **Lowerer → physical owner.** [ProjectionFormat](../../../crates/zerogravity-gpu/src/quantization.rs)
  separates staged, resident and mandatory packed implementations. A known
  codec, a successful build or a shared PCI identity grants no execution.
  Recheck ISA/subgroup, compiler/image/ABI, shader indexing, ranges, memory
  and actual completion. Never retag a wave32 layout as a warp or subgroup.
- **Acceptance.** Reuse upstream GGML/llama.cpp or vLLM work when compatible.
  Check exact outputs, every changed state domain, cancellation/retry and
  physical fault retirement before matched timing. Select by measured regime;
  keep correct reusable primitives dormant when a selector loses. Record new
  transfers here and evidence with the [owning tasks](TODO.md#cross-backend-optimization-reuse),
  not in a runtime feature checklist.

## Earlier implementation map — October

24Oct: approved Qwen/Gemma HF sources and original references are now
imported on x2. Source20's actual shared HIP full64/full35 lifecycle unit passes;
natural Qwen comparison and learned Gemma PLE-hit coverage advance separately.
The earlier inventory/cache and whole-model blockers below retain their dates.
ROOT reviewed Astra's next Vulkan unit:
reuse full Gemma E2B traversal/oracle; add priced source-owned pipeline
preparation/retirement, full-K output-row tiling and effective binding limits.
Pi implements in a MAIN-readonly isolated candidate; no new Vulkan model or
performance qualification yet, and no heavy local build during quiet timing.

### Shared components and remaining implementations

| Component | Current shared scope | Remaining backend work |
|---|---|---|
| Source identity, authenticated windows, bounded small-window reuse | Core/artifacts, automatic for existing Qwen/Gemma callers | Same source/mutation/pressure/cancel checks on each actual route |
| Complete-cost residency policy | Pure host+device cost selection; qualified-provider availability separate | Each adapter derives its whole live inventory; unavailable implementations stay unavailable |
| Physical identity, arbiter, queue, leases, state roots, completion/quarantine | Existing common engine | Qualify actual provider behavior; HIP and Vulkan on one PCI GPU share one physical budget |
| Original-flight access and finite-certificate lookup | Shared resident/native adapters; full owners and exact ranges retained | Compile and exercise affected actual backends; CUDA proofs do not qualify HIP/Vulkan |
| Immutable prepared launches and RMS/GDN storage reuse | Implemented through existing CUDA launch adapters | HIPRTC and SPIR-V implementations under the same semantic plan and arithmetic contract |
| Source-derived BF16 matrix/row transport | Common geometry and verified-residency capsule; CUDA adapter and bounded actual HIP/Vulkan transport | Larger binding/page limits and actual learned-source consumers require their own admission and qualification |
| HF BF16 RMS, projection, attention, GDN and whole-model paths | Qualified finite CUDA source/profile tuples | Actual HIP/Vulkan implementations; preserve materialized casts/reductions and exact source/state semantics |
| Serving and benchmark profiles | Existing workers/publication, finite short-HF CUDA profile | Same source, natural feedback, full logits/state, cancellation/pressure/fault/API checks before timing |

Preparation chooses a qualified implementation once. Fresh attempts still check
source, session/root, physical generations, actual operands, epochs, cancellation
and completion. No second model loop, allocator, publisher or execution IR.
An advertised arithmetic capability is insufficient to select a kernel.

## Historical pvl-x2 readiness and subsequent finite results

- Actual PCI1002:1586/Radeon8060S/gfx1151. Existing amdgpu/KFD access;
  HIP wave32. Vulkan RADV reports default subgroup64: layouts cannot be retagged.
- Existing ROCm7.2.4 runtime/HIPRTC, hipClang/LLVM22, device libraries and BLAS;
  existing Mesa26.1.8/Vulkan loader/tools. Use per-job SDK paths before the first
  cached loader lookup; no persistent host or privilege changes are needed.
- Reported GPU pool96GiB, CPU-visible RAM about31GiB, disk about1.8TiB free.
  These are totals/readiness facts, not free-memory or model-fit proofs. Do not
  add GPU/GTT/host capacities into a fictitious combined budget.
- No current repo/approved HF cache at usual remote paths. Existing Ollama GGUF
  models are not approved HF source equivalents. Preserve exact managed source
  identity during any later authorized transfer. No new acquisition performed.
- Read-only inventory alone establishes no GPU execution, numerical or performance
  qualification. Actual bounded tests follow below. Retain gfx90c launch hold.

Current execution checkpoint: current MAIN202 +the tiny qualification delta
builds offline on pvl-x2 with installed HIP bindings53211; source/process/EOF
closure passes. First HIP attempt refused before source/client/kernel; Vulkan
found no adapter. Actual dlopen diagnosis: installed LLVM22 requiresGLIBC_2.44,
initial test process used2.42. Both failures closed cleanly and are preserved.
Existing matching glibc2.44 loader plus per-job installed library paths now
prove simultaneous HIP/HIPRTC/Vulkan/RADV load in one process. Runner-only
successor records exact loader/binary/path identities; no system/SDK/binary
mutation. Final six actual tests PASS on the same rebuilt qualification binary:
HIP/Vulkan healthy, each unknown, both shared-PCI fence directions. Initial
unknown test exposed a shadowed prior CPU oracle retaining Source; explicit
prior-owner drop fixed the fixture, preserving all weak/host/quarantine checks.
ROOT independently checked exact one-test markers, all owners/source/binary/EOF
and the final remote two-file source hashes against the stable donor. Two test
paths integrated MAIN/ISO after CUDA source closure; a declaration-format-only
correction passed assembled gate8b. Frozen CUDA binaries remain unchanged.

## Ordered complete units

- [x] Explicit compiled-provider/runtime admission before client/allocation;
  missing HIP libraries return a normal error. No automatic Vulkan/CPU fallback.
  Seven-path cold source merged MAIN/ISO; missing-library public/private tests
  and strict HIP+Vulkan/no-provider checks pass. Assembled isolated gate7 PASS
  1715Rust/0failed/88ignored/266suites plus scripted checks. Admission grants no
  arithmetic support; the actual tiny foundation is scoped below.
- [x] Foundational actual Q8 embedding→FP32Conv stateful execution, independent
  roots/completion/pressure/cancel/unknown quarantine on pvl-x2 HIP and Vulkan.
  Actual same-PCI dual-provider cohort must share one physical cap/fair queue;
  unknown work through either provider must fence both. Existing conservative
  policy may retain both provider envelopes; no new recovery policy. This
  tiny source establishes no BF16 HF primitive or learned-model qualification.
  Actual healthy compares32outputs/96history/three producer observations,
  independent initial/cached roots/stale/foreign/queue cancel/pressure/output
  lifetime and finalresident/events/physical/fixturehost0. Unknown each retains
  24real handles/64MiB; each cross-direction retains each provider's own handles
  and both128MiB envelopes until process retirement. HIP reports103079215104B,
  Vulkan79807275008B; both use the same256MiB operator cap/physical key/queue.
  Actual source, results and limitations.
- [x] Bounded actual BF16 transport through original HIP/Vulkan services on x2.
  Reviewed11path transport plus2path range correction integrated MAIN/ISO.
  Gate9 passes1715Rust/0failures/allscriptchecks before the range correction;
  corrected assembled gate10 also passes1715/0/allscriptchecks. Initial HIP whole-table comparison
  passed, then the whole-handle guard refused allocator views before row work.
  Original failed -1 remains immutable. Correction reuses original BufferRange
  exact used spans/service checks, rejects duplicateIDs/overlap and accepts
  disjoint views; no source/kernel/cap waiver. Six transport/range+two existing
  guards, strictHIPVulkan/CUDA and formatting pass. Corrected -2 actual12 modes
  PASS: both providers healthy, first/final upload unknown, row unknown, invalid
  device ID, and both shared-PCI quarantine directions. Three geometries
  1029x1024/685x1536/519x2048 cover all65536 raw BF16 patterns and repeated/
  first/middle/last selected rows byte-exact. Healthy lifecycle/root/pressure/
  cancel checks end at0; unknown retains actual handles/source/envelopes until
  original owned-process retirement. ROOT independently checked all12 exact
  test/outcome/cap/source/held-binary/group/reap/EOF records and final quiescence.
  Actual16B views have256B HIP/32B Vulkan backing. This establishes transport,
  not BF16 arithmetic, model execution, serving or performance.
  Actual source, outcomes and preserved failure.
- [ ] Portable arithmetic assembled integration: existing recorded typed embedding→ordinaryRMS→
  projection slice, same ResidentProgram traversal/service/flight, explicit
  TorchCpuBf16Avx2MixedSourceV1 contract. Reuse the existing64lane projection
  shader; preserve every RMS materialization/reduction and check actual bits.
  B1/H1024or2048/W<=32MiB, provider64MiB/physical256MiB/host128MiB diagnostic
  bounds; no model/state-root/serving grant. CUDA SM86 rsqrt/native profiles
  remain separately unavailable. ROOT reviewed runtime/reference source;
  strictHIP/Vulkan/CUDA and focused guards pass. Both authentic pinned public
  HF/Torch captures plus independent validators pass all11 boundaries. Actual
  ten-process HIP/Vulkan cohort now PASS: both healthy H1024/H2048 exact public
  boundaries plus private CPU stages/packed RMS/FP32 projection,3nodes/28
  dispatches/17readbacks/callback1/finalresident-event-physical0. RMS/projection
  unknown cuts on each provider and both shared-PCI directions retain actual
  source/234664B/pending1/unpromoted outputs/64or128MiB envelopes;0D2H/Ready/
  callback. ROOT independently reproduced exact collector/outcome/source/
  binary/reference/cap/test/group/reap/EOF checks; finaljobsnone/VRAMbaseline
  observed, notpeak. Reviewed21paths merged MAIN with freshmtimes/backups;
  ISO held for CUDA diagnostic. Next combined fullgate remains pending.
  Finite synthetic3node CPU-profile proof only; no broad32MiBgeometry, learned
  model, CUDA-specific profile, serving or performance grant. Full model parity
  needs its actual backend/reference contract, not a provider retag.
  Actual arithmetic results.
- [ ] Whole-model HF and serving profiles on each backend, with full vocabulary,
  every state domain, private natural feedback and independent concurrent roots.
  Gemma E2B whole35 bridge design
  maps direct gamma1536/grouped256/512, actual call-M/PV contraction, source
  row/full-K tiles and numeric-zero-tie262144 greedy into the original engine.
  Reviewed13path source/call/observation/tile contract checkpoint merged MAIN;
  core183/Gemma32/Qwen79/strictClippy/fmt pass. Original whole35 traversal,
  authentic gamma/unit-V roles, callM/projection/PV geometry and <=1MiB frame
  recipes preserve old profiles. Inventory prices one4MiB call; every other
  simultaneous call/frame/native owner still needs actual admission. Lowerers
  and full model/state/physical qualification continue in isolated checkouts
  from current MAIN+portable21. No second traversal/IR or monolithic fit grant.
- [ ] Before any large Vulkan matrix consumer, use the device's effective buffer
  and storage-binding limits. CubeCL's Vulkan index64 path can expose heap size
  as max_page_size; that is not a single-binding limit. Existing actual
  transport<=3MiB and arithmetic<=32MiB callers have independent small bounds.
  Gemma E2B PLE table262144x8960 BF16=4697620480B exceeds x2's effective
  0xfffffffc buffer/0xffffffff storage-binding bounds; use authenticated
  selected-row reads or checked paging. No monolithic admission/fit claim.
- [ ] Product execution/declarative packaging must use a mutually compatible
  host-libc/compiler/backend SDK closure. Preserve the actual per-job loader
  requirement in qualification; successful prefixed tests do not qualify a
  differently launched run-rocm/serving binary. Avoid global environment repair
  or repository-external configuration changes without applicable authorization.
- [ ] Matched performance after correctness. Existing owner order remains
  .8BC1+C4 superior → C8 superior →2B; Qwen27B/Gemma integrate independently,
  with their GPU qualification/benchmarks on pvl-x2 HIP. No timing promotion
  from compilation, missing reference runtime or an unmatched source/codec.

Cross-backend parity includes supported tasks and failure behavior. Numerical
profiles, compiler/device versions, measured memory and performance remain
explicit per-target evidence; an implementation flag never substitutes for it.
