# Kernels & optimization

[Models & supported checkpoints](MODELS.md) · [Quantization](#quantization) ·
[Adding a model](#adding-a-model) · [Cross-backend reuse](#cross-backend-reuse) · [Measurements](#measurements) · [Workload comparisons][baseline] ·
[Roadmap](../README.md#roadmap)

**[CPU GGUF prefill][cpu-batch].** Projection tiles hold up to 32 prompt
tokens. [Direct projections][cpu-workers] can run independent tiles
on the same CPU pool as their output stripes. Each tile packs its
inputs once for compatible sibling matrices. Above one 2 MiB input
plane, tiles run one at a time unless two admitted VNNI bands fit their
pack and stripe together in that plane. Inputs are borrowed, and each
output band must still fit separately.
On AVX2/FMA/F16C, [16 tokens share each Q4_K/Q5_K weight
block][cpu-k16] in direct dense projections. Two eight-token groups
reuse the same codes and scales. Each group uses its own [activation
scales and sums][cpu-k8]. Eight-token tails use
[paired Q8_K stripes][cpu-paired-stripes].
On x86-64, the activation pack also holds [32-code sums][cpu-k-sums]
in its existing padding. Affine K, IQ1_S and both ternary formats
reuse them across output rows. [All 15 Q8_K-backed formats][cpu-shared-k]
can decode each weight block once for four inputs. Single-token
decode uses the same kernels with one input. Q2_K and Q3_K share
Q6_K’s 16-code scale shuffles. IQ2 and IQ3 unpack signs with the
same SIMD operation as Q1_0, with opposite bit polarity.
For both prefill and decode, Q4_K/Q5_K [broadcast eight scale
bytes together][cpu-affine-scales]. Each byte shuffle selects one
scale and zero-extends it for all sixteen product lanes.
Q6_K keeps the original 16-code sums. Its AVX2 dots [widen signed
scales once per block][cpu-q6-scales] for both the correction and
the products.
Direct Q6_K shares weights across [eight tokens][cpu-panels].
[Direct Q4_0/Q4_1/Q5_0/Q5_1/Q8_0][cpu-small] stripe eight inputs
by four-code group without changing the per-token reduction.
[Q8_0/Q8_1 packing][cpu-pack] rounds the block scale and Q8_1
correction together. The transpose checks for signed −128 while
loading the input codes.
[Four-input sharing][cpu-small-four] also covers Q1_0, Q2_0, IQ4_NL,
MXFP4 and externally scaled NVFP4. Dense IQ4_NL uses one accumulation
chain from two logical inputs, even on a one-input tail. Vector and
routed IQ4_NL alternate two chains before adding any odd block.
Direct and windowed projections share [activation packs and dot
selection](../crates/zerogravity-cpu/src/source/batch.rs). Admitted prompt
windows can stripe their packs too. On AVX-512 VNNI with BW, a
[shared matrix tile](../crates/zerogravity-cpu/src/source/quantization/avx2/matrix.rs)
handles 16 or 32 inputs for tiled IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S,
IQ4_XS and Q2–6_K. Each lane holds one input. Select the decoder once
per stripe and keep four outputs across the reduction. Store a contiguous
run per input. Ragged groups feed the same weight stripe to complete
bands and the narrower tail. Paired sums
support 16- and 32-code scales without narrowing the dot. IQ1 folds
shifts and odd scales into unsigned codes and corrects once per block.
Windows and siblings reuse the same transpose for unchanged input ranges,
reader widths and sum layout. Serial multi-tile visitors retain only the
current stripe. Both XXS formats expand 32 sign masks together. Tails use
[paired readers](../crates/zerogravity-cpu/src/source/quantization/avx2/paired_low.rs)
where available. Activation scales and reductions stay input-local.
Narrow tails retain the [four-token path][cpu-mm] and row dots.
Qwen4 CPU GGUF can project independent experts together within one
activation tile. It retires them in dispatch order and sums in router
rank order. CPU gathers split at authentication boundaries; tight host
budgets retain serial reads. Sparse CPU GGUF reads prefer 128 or 256 KiB
chunks when shard manifests and the charged index fit. HIP keeps larger
chunks for contiguous transfers.
[Float projections][cpu-float] share aligned F32/F16/BF16 weight loads
across four dense or two vector-reduction inputs without changing GGML
rounding. Final tails use row dots.
[Qwen3.5][cpu-spans] can traverse up to 128 tokens per layer within
the same scratch budget. Norms, residuals, gated SiLU and four-frame
convolutions can run in parallel. Each recurrent head processes the
whole layer span in order, without stopping at projection boundaries.
[Dense GGML attention][cpu-direct-qk] splits work by KV head and key
range. Workers share [16-key blocks][cpu-extended] across readers
and write only each causal prefix, directly in head order.
With at least eight pairs of 256-wide queries per KV head in
a stripe, AVX2 gathers that head into an [aligned block][cpu-locality].
[Reader sizing][cpu-readers] uses the fewest batches that fit.
Reserve the score plane plus whichever needs more temporary space:
stripe views or one softmax head per pair.
When a full score plane limits readers, the shared CPU operator can
process [one KV head and all its queries][cpu-kv-groups] at a time.
This lets more readers share each key block without splitting any
query’s normalization or changing the retained KV layout.
Inside a Rayon worker with one KV group per pass, schedule pairs in
[full worker waves][cpu-waves] where possible. For example, on four
workers, 14/14/12/12/12 pairs leave fewer workers waiting at joins
than 13/13/13/13/12. [Softmax][cpu-causal] reuses the dots for scores
and probabilities. The next KV pass overwrites those same buffers.
For successive reader batches, [reserve each row once][cpu-score-rows]
at the plan’s longest prefix. Only the visible length participates
in the dot, softmax and value operations. The score storage belongs
to this layer call, not to retained KV or a global pool.
One task normalizes adjacent queries and dispatches their shared
[64-token value panels][cpu-panels] without waiting for other readers.
When a pass has one KV head and four 256-wide siblings, AVX2 can
[share panels across four readers][cpu-pv-scaling]. If there is
[one group per worker][cpu-channel-waves], a full quartet computes
all 256 channels in one pass (128 KiB of stack accumulators).
Otherwise two 128-channel strips let idle workers share the work.
Each reader keeps its causal suffix and each lane keeps its FMA order.
The [token-axis FP32 tile][cpu-waves] shares its AVX2 transpose
with quantized projection kernels. It is not selected: including
packing, it used more CPU time at every tested length.
Selection depends on geometry, scratch and arithmetic, not weight encoding.
Qwen3.5 and Qwen4 both validate immutable KV rows on append. Qwen4’s
indexer selects rows; the model keeps absolute mask lanes for GGML.
The same CPU QK and value kernels read those rows without rescanning
history. Selected scores use the dense exponential kernel; only the
sum restores zeros in the original eight-lane groups. Workers split
whole softmax heads and share value loads across four sibling heads,
retaining 8 or 32 absolute token lanes per output. Traces, external
proposals and BF16 rounding boundaries remain explicit.

**[CPU GGUF decode][cpu-single-reader].** A single reader with at
least 512 retained keys and head width ≥64 can use the same KV-head
and key stripes as prefill. For dense values from 512 rows, AVX2/FMA
workers share each load across four sibling queries. Each task owns
128 channels and all 32 reduction lanes for those four outputs (64 KiB
of sums). This requires whole groups of four per KV head and a width
divisible by 128.

[Streaming QK][cpu-stream-qk] finishes all sibling pairs per key
and prefetches four keys ahead on the AVX2/FMA single-reader path
(width 256, fewer than eight pairs). On x86-64, a single retained
query with this geometry and an even KV tile can share each stripe
across two adjacent KV heads when there are at least two key stripes
per worker. The dot tree and separate score scaling do not change.
Each four-sibling [value task][cpu-pv-pairs] visits rows 32 apart
in pairs. Each lane keeps a sum in a register for both FMAs, then
stores it once. Both streams prefetch four pairs ahead within the
64-row span. The shorter tail uses single updates. No V transpose
or change to sparse mask positions.

[Dense softmax][cpu-head-softmax] splits at head boundaries on
x86-64 in an existing multi-worker pool with at least two heads
and 32,768 scores. Each worker checks AVX2/FMA and FP controls,
then writes complete exponential and probability rows directly
into private output buffers. Publish only after all rows finish.
Keep the ordered eight-lane groups, FP64 sum and reciprocal, F32
inverse and serial fallback. Sparse masks stay on their own path.

Native Qwen3.5 GGML token drafts enter the existing CPU pool once
for the dependent operators. In a multi-worker
pool, [untraced recurrence][cpu-decode-heads] splits independent
value heads across workers. When snapshots or the committed root
share the prior bank, workers initialize [disjoint proposals][cpu-private-gdn].
For [128-wide columns][cpu-gdn-columns] on x86-64 with AVX2/FMA
and source FP controls, each worker combines rounded decay and the
K dot on a local column. Only the final rank-one update reaches
proposal storage. Other widths and fallback workers decay the
whole head first. Both check the output and completed matrix.
Unique private banks still update in place. Provider callbacks,
reference sessions and publication stay outside that scope.

For shared [convolution history][cpu-conv-proposal], the
untraced native GGML step reads the three prior samples per
channel and produces the raw row and shifted history together.
It replaces only the private draft's history, after checking
the raw row. Unique histories still shift in place. Both paths
use four rounded FP32 products and three left-to-right adds.

[Grouped RMS][cpu-grouped-rms] checks the whole input before
normalizing. For widths ≥128 divisible by four, x86-64 AVX2
workers with source FP controls transpose blocks of rounded
FP32 squares. Each FP64 lane sums one head in source order.
Remaining heads and other widths or workers use scalar sums.
Both paths apply the inverse and weight separately and check
the completed output.

[Exclusive Qwen3.5 appends][cpu-append] move the existing KV row
lists into a private draft for immediate forward and transactional
prefill. Until publication, errors or cancellation return the original
prefix to the session. Snapshots and independently returned drafts
still own separate lists. `KvSlabs::logical_bytes` counts even shared
rows without scanning history.

[Serial finite checks][cpu-finite] scan the whole FP32 slice.
The portable fold rejects all-ones exponents. On x86-64 with
AVX2, slices of at least 4 KiB use the unsigned maximum after
shifting out each sign bit. Both paths reject infinities and
NaNs without floating-point comparisons. The prior-state and
publication checks remain separate.

[Attention validation][cpu-attention-checks] checks each QK dot
and score for finiteness, each exponential and probability for
range, and both products for exact scale bits. With source FP
controls and AVX2, planes or heads of at least 1,024 elements
use wider comparisons. The separate PV check uses an unsigned
maximum at that size on AVX2. It keeps the sign bit to reject −0.

[Parallel validation][cpu-state-checks] remains opt-in. The shared
GDN proposal can check banks ≥256 KiB in 128 KiB chunks before
allocation. `runtime::check_rows` returns the earliest input error
in slice order. Qwen3.5 keeps both prior and draft scans serial:
shorter scans cost more CPU and did not reliably shorten decode.

For [single-row siblings][cpu-siblings], `GgmlBatch::matvec_siblings`
binds the matrices to one direct source and one immutable input.
Adjacent matrices with the same activation encoding share a pack.
Inside a multi-worker pool, each sibling can split its own output
rows without waiting for the previous matrix. The dot geometry,
scales, checks and result order stay matrix-local. Native untraced
Qwen3.5 uses this for GDN inputs, Q/K/V and FFN gate/up on unscaled
GGUF. Traces, reference sessions and providers keep their call order.

For the following unscaled packed GEMVs, x86-64 workers prefetch
weights with an L2 hint and check each range while it is local.
Ranges contain whole rows and never change the logical reduction.

- [Large matrices][cpu-streaming] (≥16 MiB, rows ≤4 KiB): two rows
  ahead in ranges up to 32 KiB.
- Q4_K/Q5_K/Q6_K (256 KiB to <16 MiB per matrix or window): ranges
  up to 128 KiB. Hint four [narrow rows][cpu-narrow-k] ahead at
  512–1,024 B per row and two [mid-width rows][cpu-mid-k] ahead at
  1,025–1,536 B.

The tile size does not determine how products are summed.
[Qwen3.5][cpu-ggml] and [Qwen4][logical-q4] use logical GGML batches
of up to 512 tokens. For Qwen4, each expert's reduction depends on its
total routes in that batch, not just the rows in the current tile.
[Cross-tile dispatch][dispatch-q4] keeps the 32-row projections and
expert rank order. [Retiring ranked rows early][dispatch-q8] lets Qwen4
try the whole logical batch under the same scratch lease, splitting before
projection if the live rows do not fit.

**[Indexed BF16 CPU prefill](../crates/zerogravity-model-qwen35/src/reference/state/prompt.rs).**
The private single-slot worker stages up to eight causal positions.
FFN and Gated DeltaNet projections share weight reads. Attention uses
its original per-position reductions. Only one position commits per
turn; memory pressure can shorten the tile or select a serial step.
When indexed weights exceed the configured host budget, the same worker
reads [verified output rows](../crates/zerogravity-cpu/src/source/window_projection.rs)
from the original shards. Each dot still spans the full input width.
Owned and windowed weights use the same AVX2 reduction and BF16 casts.

**[ROCm GGUF prefill][matrix].** On gfx1151 the resident schedule admits
up to 128 positions for one active slot. Competing slots retain 32-token
turns. Attention appends the private KV suffix once and recycles up to 32
rows of score scratch at the live padded pitch. Convolution and Gated
DeltaNet consume positions in order within the same private flight.

- [Matrix tiles](../crates/zerogravity-gpu/src/hip/packed_matrix.hip):
  Q2–6_K, IQ4_XS and IQ1–3 share decoded weights and Q8_K codes over
  32 or 64 inputs and 32 outputs. Integer WMMA computes eight independent
  source lanes. Split wide scaled codes into signed low and high bytes,
  then recombine **before** FP32 conversion. IQ1_M uses the second product
  for its signed offset. Q8_0 and IQ4_NL stage four independently scaled
  blocks at a time, sharing byte dots across up to 32 output channels
  and 64 inputs. Interleave channel runs for shared-memory reads and
  pad the stride between blocks to separate simultaneous writes.
- [Narrow tiles][gpuq] retain wave sharing and handle tails, indexed
  planes and decode. Both widths use the same [wave-local pack][pack]:
  exchange code bytes and reduce signed 16- and 32-code sums in registers
  for the 80-word Q8_K record.
- [RMS](../crates/zerogravity-gpu/src/hip/ordered_f32.hip) accepts a
  parallel sum only if an error interval proves the same rounded FP32
  mean as source-order FP64 accumulation. Ambiguous rows replay serially.

**[ROCm windows](../crates/zerogravity-gpu/src/resident_program/window_projection/physical.rs).**
Stage transient uploads as writes in the consuming flight. Keep resident
weights and committed banks on their original leases. Only the terminal
readback establishes completion. Aligned resident F16/BF16 projections
interleave eight columns from 32 channels on upload; lookup and streamed
rows stay in source order. Both layouts retain ordered FP32 dots.

**—** No path · **○** Implemented · **◔** Selected · **◑** Verified ·
**◕** Measured gain · **●** Repeated gains across shapes or workloads

**★ Mature (highly optimized)** · Stars link to gains that also hold in
end-to-end requests across workloads. A star rates one operation on one
backend, not the [whole model](MODELS.md). It doesn’t imply engine parity.

**†** Diagnostic or retained candidate only. Selection depends on device,
format and shape. Verification checks a reference in that scope.

| Pipeline · Qwen | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| [BF16][bf] · multi-token prefill | ◕ | ● | — | — |
| BF16 · cached decode | ● [★][decode] | ◕ | — | ◑† |
| [GGUF][matrix] · multi-token prefill | ● | — | — | [◕][cpu-batch] |
| [GGUF][gg] · token-serial prefill | ◕ | ◑ | ◔ | ◑ |
| [GGUF][matrix] · single-token decode | ◕ | ◑ | ◔ | [◕][cpu-mv] |
| [Qwen4 original and split GGUF](MODELS.md#qwen4-35b-a3b) · greedy prefill and decode | ◑ | — | — | ◑ |
| [Qwen3.5 Base FP8](MODELS.md#dynamic-fp8) · dynamic W8A8 | — | — | — | ◑† |

Linux results: mainly Radeon 8060S (gfx1151), RTX 3060 Laptop, RADV and
Ryzen 7 5800H. [Vulkan serving][vk] has a 1-in/1-out smoke test,
not full-model parity. [Ordinary GPU GGUF][serve] for Qwen3.5 and
Qwen3.8 accepts 512–32,768 positions in steps of 256 on Linux gfx1151,
subject to admission. Qwen4 uses [a separate context policy](OPENAI.md#managed-indexed-and-qwen4-text-on-linux).

## Cross-backend reuse

The [transfer list](../.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md#reusable-optimizations-by-backend)
maps each optimization to its CPU, ROCm/HIP, CUDA and Vulkan implementations
and remaining ports. Read the tables below for measured scope.

- **Share input work.** Qwen3.5 CPU prefill groups Q/K/V, GDN inputs
  and gate/up. Direct and windowed CPU projections retain one compatible
  pack per immutable tile. After full K/V, a cropped query can borrow
  just the matching suffix. Qwen4 also shares the tile with its indexer.
  On GPU, the [resident projection schedule](../crates/zerogravity-gpu/src/resident_program/projection.rs)
  reuses the previous projection’s activation codes and parameters on
  ROCm, CUDA and Vulkan. It requires the same input, [codec and width](../crates/zerogravity-core/src/numerics.rs)
  and storage layout. A packed HIP dot cannot consume a word-per-code
  buffer. HIP windowed gate/up and normalized mixer siblings also share
  a compatible pack and block certificate in one ordered flight. Weight
  scales, bias corrections and row checks stay per matrix.
- **Share projection kernels across rows.** The [word-per-code launch](../crates/zerogravity-gpu/src/quantization/gemv.rs)
  uses one matrix for independent inputs, with separate codes, factors
  and outputs per input. Single rows compile without batch indexing.
  Q4_K and Q5_K join Q4_0, Q4_1, Q8_0 and Q6_K in the
  [batch diagnostic](../crates/zerogravity-gpu/src/quantization/batch_qualification.rs).
  Only HIP gfx1151 admits affine K in resident execution.
- **Share window reads.** [VerifiedMatrix](../crates/zerogravity-artifacts/src/source_weights/tensor_window.rs)
  visits authenticated row tiles, including expert planes. Use
  [VerifiedProjection](../crates/zerogravity-artifacts/src/source_weights/tensor_window/projection.rs)
  for GGUF weight/scale pairs. Synchronous readers may recycle a window
  after the callback; uploads retain it until actual completion.
- **Share the schedule, not the tile size.** CPU Qwen3.5 and Qwen4 use
  [one logical batch rule](../crates/zerogravity-cpu/src/ops.rs).
  The [resident row planner](../crates/zerogravity-gpu/src/resident_program/row_schedule.rs)
  keeps state updates and causal reads together, reuses temporary storage
  only after the last reader and preserves values for final readout.
  Packed HIP executes 16/8-row tiles. The [host probe](../tools/gpu-qualify/README.md#host-only-gguf-prefill)
  prices 8/4/2-row word-per-code tiles with separate status storage.
  A [CUDA diagnostic](../tools/gpu-qualify/README.md#cuda-gguf-prompt-comparison)
  binds those tiles through the same executor. No production CUDA or
  Vulkan prompt selection or device parity claim.
- **Keep intermediate results resident.** The HIP [window projector](../crates/zerogravity-gpu/src/resident_program/window_projection.rs)
  uses the resident program’s bounded finite checks and packed dots. For
  [stream mixing](../crates/zerogravity-gpu/src/resident_program/window_projection/mix.rs),
  one submission carries normalized rows through both projections and the
  gate; only the mixed rows, scatter gates and status return. [Mapped expert
  chains](../crates/zerogravity-gpu/src/resident_program/window_projection/swiglu.rs)
  share admitted weight pages and completion without combining reductions.
  [Half rows](../crates/zerogravity-gpu/src/hip/half_rows.hip) reuse transposed
  tiles across dense inputs and preserve serial FP32 accumulation. See
  [measured scope and remaining host transfers](../.agents/docs/CURRENT_BASELINE.md#qwen4-35b-a3b-rocm).
- **Select per backend.** [GPU projection formats](../crates/zerogravity-gpu/src/quantization.rs)
  distinguish portable, restricted resident and packed-only dots.
  A compatible activation alone never enables an unqualified kernel.

### Adding a model

Bind operations, not a list of model-specific optimizations. The
[model crate](../.agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md#model-template)
owns tensor roles, axes, ties, scales, traversal, masks, persistent state
and readout. Reuse the [complete fast path](../.agents/plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md#fast-path-composition)
wherever those contracts match. Trace a real prompt and decode step: does the
next operation consume the prepared buffer directly, or did the adapter add
a host readback, synchronization, repack or smaller batch? Check the selected
route on both the new model and an existing optimized consumer. Fix shared
gaps at their owner; a separate performance path requires explicit opt-out.

| What the model supplies | Shared implementation | What stays specialized |
|---|---|---|
| Independent rows of an original floating-point `[out,in]` matrix | [`output_first_rows_into`](../crates/zerogravity-cpu/src/source/projection.rs) stripes weights over bounded input tiles; contiguous or strided output | [BERT](../crates/zerogravity-model-bert/src/source.rs) adds bias; [Gemma4 audio](../crates/zerogravity-model-gemma4/src/audio/source.rs) clips around authenticated BF16 windows. Source reductions only, not Torch rounding. |
| Authenticated original `[out,in]` windows | [`project_output_first`](../crates/zerogravity-cpu/src/source/window_projection.rs) assembles token-major outputs across tiles | Gemma4 text and audio keep their casts and clipping. Qwen uses the same row visitor with `project_bf16_window` for single-row Torch arithmetic and per-window identity. |
| Identical input rows for multiple GGUF projections | [`matvec_siblings` or `SourceBatch`](../crates/zerogravity-cpu/src/source/batch.rs) or [`GgufInput`](../crates/zerogravity-cpu/src/source/gguf.rs) for windows; shared weight stripes and compatible activation packs | Qwen3.5 groups dense siblings; Qwen4 preserves routed expert counts. A physical tail does not change the logical reduction. |
| Dense GGML attention over immutable FP32 KV prefixes | [`GgmlBatch::attention_batches` and `attention_batch_retained_in`](../crates/zerogravity-cpu/src/ops/attention.rs) share keys and values across readers. Pass one `AttentionScores::new(tokens)` per plan, or use `attention_batch_retained` for a single batch. | Plan inside the existing worker pool for wave sizing. The model owns append order, visible prefixes, padding and gates. Use the single-reader or selected-position operators for other access patterns. |
| Causal layers with row-local work after the final persistent update | [`CausalTail` and `OutputRows`](../crates/zerogravity-core/src/optimization.rs) separate required writes from all, last or no residual rows | [Qwen3.5](../crates/zerogravity-model-qwen35/src/forward.rs) advances KV or recurrence in every layer. [Qwen4](../crates/zerogravity-model-qwen35/src/qwen4/residual.rs) also advances index and lookup history. [Gemma4 text](../crates/zerogravity-model-gemma4/src/text/original.rs) derives KV owners from the source geometry. |

For example, a read-only layer **between** two writers still feeds the
second writer. A read-only suffix after it can be skipped for state-only
tokens. Do not skip a writer's own update. Use full traversal for taps,
unknown dependencies or cross-row consumers such as bidirectional attention.
A request batch is not a temporal sequence.

For a genuinely new operation, define its arithmetic and effects before
specializing the kernel. Select by shape, numerical contract, device limits
and admitted workspace. Compare the optimized path with full execution,
including state after continuation and rollback. A new model using known
operations needs no new backend switch; a new lowering still needs its own
[backend qualification](../.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md#composition-rules).

## 1 · Load & embed

| Kernel family / optimization | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| Verified tensor windows · slice, stage, reuse | ◑ | ◑ | ◑ | ◑ |
| [Split GGUF][split] · authenticated shard-local reads and [extent index size checks][extent] before scanning weights | — | — | — | ◑† |
| [Qwen4 native text][native-q4] · [paired snapshots][pair-q4], byte ranks and high-effort framing | — | — | — | ◑† |
| [Qwen4 per-layer embedding][ple] · integer lookup, [bounded grouped reads][gathers-q4] and [scaling][ple-scale] | — | — | — | ◑† |
| [Qwen4 PLE][streams] · stream gates and [dilated F16 convolution][ple-dot] | — | — | — | ◑† |
| BF16 · gather, widen, pack, transpose | ◑ | ◑ | ○† | ◑† |
| [GGUF embedding][embed] · Q8_0 / Q6_K row decode | ◑ | ◔ | ◔ | ◑ |
| [Affine GGUF embedding](../.agents/plans/model-execution/TODO.md#execution-foundations) · Q5_K tied rows; Q4_K device fixture only | ◑ | — | — | ◑ |
| Tied embedding / output weights · reuse backing | ◑ | ◑ | ◔ | ◑ |
| Streamed BF16 projection weights | ○† | ◑ | — | ○† |

## 2 · Normalize & project

### Dense math

| Kernel family / optimization | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| [Source arithmetic][float] · exact casts, rounding, fused multiply-add | ◑ | ◔ | ◔ | ◑ |
| RMSNorm · squares, reduction, inverse, weight | ◑ | ◑ | ◔ | ◑ |
| [Torch CPU arithmetic][fp-order] · zero-centered RMSNorm with BF16 rounding | — | — | — | ◑† |
| [GGUF · ordered RMSNorm and residual adds with finite checks][position] | ◑ | — | — | — |
| Residual + RMSNorm · packed projection input | ◕ | ◑ | — | — |
| F32 · ordered dot / GEMV | ◔ | ◔ | ◔ | ◑ |
| F32 · small tiles, paired / batched products | ◑ | ○ | — | ○† |
| [BF16 GEMV][hip] · lane reductions, full-width tiles | ● | ◕ | ○† | ◕† |
| [BF16 GEMM][cuda] · WMMA / MMA, vector and warp loads | ● [★][tiles] | ● | — | — |
| Vendor GEMM · rocBLAS / cuBLAS | ◑ | ○ | — | — |
| [Fixed-order CPU dots][fixed] · Haswell F32, Zen Q8_0 × F32 | — | — | — | ○† |
| Grouped QKV, gate/up · share inputs or pack outputs | ◕ | ◑ | — | [◑](#cross-backend-reuse) |

### Quantization

[Packed weights][formats] × activation. All **24** GGML weight types without
external scales have projection implementations on [CPU][cpuq] (portable
Rust + AVX2/FMA/F16C) and [ROCm][gpuq] (Linux gfx1151).
An [external output scale][scaled] multiplies the completed dot even for
Q8_0. Direct Qwen3.5 CPU plans preserve the pair through execution,
including the separate NVFP4 readout on AXERA 2B. Product and device
paths remain closed. Q8_1 and Q8_K are activation partners. Q4_K_M
is a file mix, not a dot type.

| Weight × activation / optimization | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| Q8_0 × Q8_0 | ◕ | ◔ | ◔ | ◑ |
| Q4_0 × Q8_0 · signed nibbles | ◑ | ◔ | ◔ | ◑ |
| Q4_1 × Q8_1 · offset | ◑ | ◔ | ◔ | ◑ |
| [Q5_0 × Q8_0 · Q5_1 × Q8_1][q5] | ◑ | — | — | ◑ |
| Q1_0, Q2_0 × Q8_0 · grouped dots | ◑ | — | — | ◑ |
| Q2_K, Q3_K × Q8_K · minima / high plane | ◑ | — | — | ◑ |
| [Q4_K, Q5_K × Q8_K](../crates/zerogravity-gpu/src/quantization/affine_k.rs) · affine corrections | ◑ | ○† | ○† | ◑ |
| Q6_K × Q8_K · signed subscales | ◑ | ◔ | ◔ | ◑ |
| IQ4_NL × Q8_0 · IQ4_XS × Q8_K · lookup | ◑ | — | — | ◑ |
| [IQ1_S, IQ1_M × Q8_K][grids] | ◑ | — | — | ◑ |
| [IQ2_XXS, IQ2_XS, IQ2_S × Q8_K][grids] | ◑ | — | — | ◑ |
| [IQ3_XXS, IQ3_S × Q8_K][grids] | ◑ | — | — | ◑ |
| [TQ1_0, TQ2_0 × Q8_K · ternary][ternary] | ◑ | — | — | ◑ |
| [MXFP4 × Q8_0][grids] | ◑ | — | — | ◑ |
| [GGML NVFP4 × Q8_0, F8_E4M3 × F32 · output scales][scaled] | — | — | — | ◑† |
| [Qwen4 split GGUF][dense-q4] · scalar and per-row scales after dense dots | — | — | — | ◑† |
| [Qwen4 routed projections][routed-q4] · scalar, per-expert and per-row-per-expert scales | — | — | — | ◑† |
| SafeTensors E4M3FN · weight-only, 128×128 scales | — | — | — | ◑† |
| [SafeTensors E4M3FN][fp] · dynamic W8A8, 128-channel activation groups | — | — | — | ◕† |

| Projection optimization | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| Activation scales, codes, sums, composite factors | ◑ | ◑ | ◑ | ◑ |
| [Fused block preparation][pack] · 1/2/4/8 inputs | ◑ | ◑ | — | — |
| [GGUF · packed activation bytes and Q8_K subgroup sums][matrix] | ◑ | — | — | — |
| [GGUF · adjacent projections reuse word-per-code inputs](../crates/zerogravity-gpu/src/resident_program/projection.rs) · host plan checked, device validation pending | ◔ | ◔ | ◔ | — |
| Packed integer dots + sibling activation reuse | [◕][rows] | — | — | [◑](../crates/zerogravity-cpu/src/source/batch.rs) |
| [Split GGUF][cpu-input] · reuse input packs across tiles and siblings | — | — | — | ◑† |
| [SIMD packed dots][simd] · no expanded weight cache | — | — | — | ◕ |
| [AVX2 · Q8 activation packing, signed Q8 dots and K-block scales][cpu-mv] | — | — | — | ◑ |
| [GGUF · weight stripes across prompt rows and AVX2 activation maxima][cpu-stripes] | — | — | — | ◕ |
| [GGML · 13 K/IQ types, integer block reduction from eight inputs][dots-q4] | — | — | — | ◑ |
| [GGML · dense and routed F32, F16 and BF16 reductions][dots-q4] | — | — | — | ◑† |
| Independent input rows per projection | ◑ | ◑ | — | [◑][cpu-batch] |
| [Split GGUF][cpu-batch] · share authenticated windows across [prompt rows][prompt-q4] | — | — | — | ◑† |
| Tiled GGUF matrix multiplication | [◕ · 16/8 tokens][matrix] | — | — | [◕ · 16/8/4 tokens][cpu-k16] |

Native HIP dot4 covers **16** formats: Q5_0, Q5_1, Q8_0, Q4_K, Q5_K,
Q6_K, TQ1_0, TQ2_0 and the [seven IQ1/2/3 variants plus MXFP4][grids].
The other eight have single-row implementations, not these prompt tiles.
Prompt tiles reuse weights across columns but keep the same arithmetic
as decode, not stock MMQ rounding. Only Q5_1 here uses Q8_1.
CUDA request batches are not prompt tiles.
[Low-bit trials][low] used requantized files; exact execution does not
establish text quality.

**[Dynamic FP8][fp].** For each token, the CPU computes a scale per
128-channel activation group and rounds to E4M3FN. It reduces products
in eight ordered FP32 lanes, multiplies by the activation scale and then
the source scale for that 128×128 weight block, adds groups in order and
rounds to BF16. The tied embedding and output weights stay BF16. This
differs from weight-only dequantization and GGML output scaling.

The Rust kernels follow the [ordered PyTorch CPU reference][fp-order]
without requiring PyTorch at runtime. [Replay through 1,156 tokens][fp-state]
matched every logit and all sampled state. The separate short `bmm`
control differed. Early projection timings predate the rounding fixes.

The [single-slot CPU path][fp-window] shares packed
weights and KV reads across up to eight prompt positions. Each position
keeps its own rotation, causal extent and ordered PV tail. Publication
remains one token per turn.

## 3 · Attention & recurrence

| [Attention][attention] | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| RoPE · angles, sin/cos, partial rotation | ◑ | ◑ | ◔ | ◑ |
| [GGUF · direct partial RoPE over Q/K][position] | ◕ | — | — | — |
| Shared rotary tables / batched positions | ◕ | ◑ | — | — |
| GQA · QK, scale, causal mask, softmax, PV, gate | ◑ | ◑ | ◔ | ◑ |
| [Torch CPU attention][fp-attention] · BF16 rotary products and sigmoid gate, widened QK, causal softmax and ordered 256-channel PV panels over immutable KV rows | — | — | — | ◑† |
| [GGUF · direct FP32 QK and PV][direct] | ● | — | — | — |
| [GGUF · AVX2/FMA value reduction over KV slabs][cpu-pv] | — | — | — | ◕ |
| [GGML · eight-lane prompt PV and 32-lane vector PV][cpu-ggml] | — | — | — | ◑ |
| GGUF · [shared KV across sibling heads][cpu-paired-pv] and [value panels across adjacent queries][cpu-causal] | — | — | — | ◕ |
| [GGML · bounded score windows by KV head][cpu-kv-groups] | — | — | — | ◑ |
| [Qwen3.5 GGUF · immutable KV rows checked at retention, reused by QK/PV][cpu-kv-check] | — | — | — | ◕ |
| [Qwen3.5 GGUF · shared RoPE phases and final-layer KV-only prefix][cpu-final-attn] | — | — | — | ◕ |
| [GGUF · ordered FP32 softmax and causal masking][ordered] | ◕ | — | — | [◑][cpu-mv] |
| Grouped heads · compact KV, ordered scores / PV | ◕ | ◑ | — | [◕][cpu-grouped] |
| [Qwen4 sparse indexer][qsa] · grouped keys and [causal selection][sparse-q4] | — | — | — | ◑† |
| [Qwen4 attention][walk] · selected KV, [absolute mask lanes][logical-q4], [sparse prefill and decode][sparse-q4], grouped heads and sigmoid gate | — | — | — | ◑† |
| Direct paged attention · no dense history rebuild | ◑ | ◔ | — | — |
| [FlashAttention 2 / FlashInfer decode][flash] · optional | — | ○ | — | — |
| Sliding / shared KV, proportional RoPE, value norm | ○† | ○† | ○† | ◑† |

| [Gated DeltaNet][gdn] | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| Causal convolution · history, SiLU | ◑ | ◑ | ◔ | ◑ |
| [GGUF · FP32 convolution and GDN coefficients][ordered] | ◕ | — | — | — |
| [Qwen4 GDN][walk] · tiled value heads, SiLU convolution and sigmoid output gate | — | — | — | ◑† |
| [Torch CPU GDN][fp-order] · padded first-token chunk and [two-pass cached recurrence][fp-prefill] | — | — | — | ◑† |
| Q/K normalization, sigmoid β, softplus, log decay | ◑ | ◑ | ◔ | ◑ |
| Recurrent dot, residual, fused update, readout | ◑ | ◑ | ◔ | ◑ |
| [GGUF · fused FP32 recurrence and finite checks][columns] | ● | — | — | — |
| [GGUF · AVX2/FMA fused recurrence updates and dots][cpu-gdn] | — | — | — | ◕ |
| [GDN heads · shared input validation, tiled Q/K and grouped RMS][cpu-heads] | — | — | — | ◑ |
| Chunk prefill · cumulative decay, Gram, triangular solve, recompute, state | ◕ | ◑ | — | — |
| Cached batch · private conv / recurrent updates, gated RMS | ◕ | ◕ | — | — |

## 4 · Feed forward & read out

| Feed-forward network | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| Ordered exp, sigmoid, SiLU, gate × up, down projection, residual | ◑ | ◑ | ◔ | ◑ |
| [GGUF · fused SiLU and sigmoid gates with finite checks][ordered] | ◕ | — | — | — |
| [GGUF · eight-lane AVX2/FMA SiLU][cpu-mv] | — | — | — | ◑ |
| Compact BF16 FFN · SiLU lookup, multiply, pack | ◕ | ◔ | — | — |
| [Gemma][gemma] · GELU, layer inputs, scaling, soft cap | ○† | ○† | ○† | ◑† |
| [MoE][moe] · router, top-k, expert projections, combine | — | — | — | ○† |
| [Qwen4][streams] · residual mixing, injection and readout | — | — | — | ◑† |
| [Qwen4 MoE][streams] · [per-expert reductions][logical-q4], [tie ordering][sparse-q4] and gated shared expert | — | — | — | ◑† |
| [Qwen4 Q4 · grouped expert dispatch across tiles][dispatch-q4] | — | — | — | ◕† |

| Readout | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| Final RMS, vocabulary projection, full logits | ◑ | ◑ | ◔ | ◑ |
| [Greedy][greedy] · partial winners, tie reduction, token feedback | ◑ | ◕ | ◔ | ◑ |
| Batched greedy · independent winners | ◑ | ◑ | — | — |
| [Qwen4 greedy][generate-q4] · native feedback through stop, bit-exact Haswell replay on [Q4][stop-q4] and [Q8][stop-q8] | — | — | — | ◑† |
| [Qwen4 Q4 · retain packed output tiles across readouts][retained-q4] | — | — | — | ◕† |
| [Qwen4 text streaming][utf8-q4] · incremental UTF-8 and terminal flush | — | — | — | ◑† |

## 5 · State & scheduling

| Kernel family / optimization | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| [KV / recurrent state][state] · append, gather, scatter, copy | ◑ | ◑ | ◔ | ◑ |
| [Qwen4 state][state-q4] · [cold fit check][prepare-q4], KV, compressed keys and recurrent bank admission | ◑ | — | — | ◑ |
| [Qwen4 scheduler][scheduled-q4] · [resumable prefill][resume-q4], [owned sessions][worker-q4], [SDK and HTTP](OPENAI.md#managed-indexed-and-qwen4-text-on-linux) | ◑ | — | — | ◑ |
| [Dynamic FP8 CPU][fp-host] · host memory admission, cancellation before publication, same-session rewind and replay | — | — | — | ◑† |
| Grouped state copies, paged append, private tails | ◑ | ◑ | — | — |
| [GGUF · incremental append to private prompt KV][position] | ◕ | — | — | — |
| [Prefix reuse][history] · shared pages, restore, eviction | ● [★][reuse] | ◑ | — | — |
| [Optional RAM / SSD tiers][tiers] · spill, promote, defer export | ◕ | — | — | — |
| BF16 · chunked prefill, compatible decode batches | ● [★][prefill] | ◕ | — | — |
| [GGUF batches][batch] · multi-request decode / graph replay | — | ◑ | — | — |
| [Bound launches][program], aliases, strided views / copies | ◑ | ◑ | ◔ | — |
| [GGUF · precomputed source hashes for kernel IDs][hashes] | ● | — | — | — |
| [Finite checks][checks], fused copy checks, merged device status | ◑ | ◑ | ◔ | — |
| [GGUF · combined row diagnostics and finite checks][matrix] | ◑ | — | — | — |
| [Queue, leases, completion and fault quarantine][parity] | ◑ | ◑ | ◑ | — |

**State and memory limits.** On gfx1151 the [window projector](../crates/zerogravity-gpu/src/resident_program/window_projection/weights.rs)
reserves private state for all active slots before placing shared weights.
Resident dots and gathers read their original device pages. Only matrices
that did not fit stream from the source. The host still coordinates turns,
small coefficients, activation transfers and publication.

The [Qwen4 CPU checks](MODELS.md#qwen4-35b-a3b) reserved session state
under a host budget and streamed output weights by default.
[Retaining the Q4 output tiles][batch-q4] cut logical reads at the cost
of extra memory and higher physical reads. The [FP8 diagnostic][fp-host]
reserves each proposed state alongside the current state. Temporary
workspace is released after computation. Snapshots share the state
reservation until the last reference drops. Restoring a snapshot
invalidates stale proposals without retracting output.

[ROCm prefix reuse][reuse] covers the tested 0.8B and 2B BF16 paths.
Optional RAM and SSD placement does not imply independent eviction
policies for GPU, RAM and SSD.

## Other pipelines

| Kernel family / optimization | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| [Encoder][encoder] · LayerNorm, GELU, bidirectional attention, mean / L2 pool | — | — | — | ○† |
| [Audio][audio] · FFT magnitude, strided 2D and causal depthwise convolution | — | — | — | ○† |

## Measurements

These are comparisons against earlier ZeroGravity implementations unless
noted otherwise. Read the timing boundary for each row: for example,
Qwen4's first readout excludes source authentication, while the full
request includes it. The [cross-engine results][baseline] still show
large prefill gaps against llama.cpp HIP on quantized Qwen3.5.

**[CPU prefill scaling][cpu-pv-scaling].** Compare the same IDs on the
same cores against both prior Rust and llama.cpp, in both orders. Check
absolute time at each length and how much time grows beyond linear:
`T(long) − T(short) × long_IDs / short_IDs`. A kernel can win at 8K
and still lose ground at 16K. Compare process CPU time and wall time
separately. Check worker occupancy, competing work and actual upstream
layout before attributing a change to arithmetic. Keep losses visible.

| Compared scope | Before → after | What changed |
|---|---:|---|
| [ROCm Q4_K_M][hashes] · 0.8B, 2,042+128 | 10.59 → 8.95 s | Compile-time HIP source hashes, diagnostic capacity |
| [ROCm Q8_0][hashes] · 0.8B, 2,042+128 | 17.63 → 14.83 s | Same host change; identical device launch counts |
| [ROCm Q4_K_M][matrix] · 0.8B, 2,042+128 | 13.46 → 10.77 s | Matrix prefill and vector decode, diagnostic capacity |
| [ROCm Q8_0][matrix] · 0.8B, 2,042+128 | 18.98 → 17.02 s | Same change; first Short after warmup regressed on both files |
| [ROCm Q4_K_M][position] · 0.8B, 2,042+128 | 17.08 → 13.46 s | RMS, residual, RoPE and KV together, diagnostic capacity |
| [ROCm Q8_0][position] · 0.8B, 2,042+128 | 23.54 → 18.98 s | Same change; RMS alone took longer in a short trace |
| [ROCm Q4_K_M][ordered] · 0.8B, 2,042+128 | 26.98 → 17.08 s | Ordered FP32 producers together, diagnostic capacity |
| [ROCm Q8_0][ordered] · 0.8B, 2,042+128 | 33.29 → 23.54 s | Same combined change; no separate gate-only latency claim |
| [ROCm Q4_K_M][columns] · 0.8B, 2,042+128 | 33.59 → 27.23 s | Fused recurrence, full request at diagnostic capacity |
| [ROCm Q8_0][columns] · 0.8B, 2,042+128 | 39.28 → 32.35 s | Same test; both files saved 1.05 million launches per request |
| [ROCm Q4_K_M][direct] · 0.8B, 2,042+128 | 60.64 → 37.93 s | Earlier direct QK and PV, separate paired runs |
| [ROCm Q8_0][direct] · 0.8B, 2,042+128 | 68.70 → 38.69 s | Same test; llama.cpp still faster with different outputs |
| [ROCm Q4_K_M][prompt] · 0.8B, 2,042+128 | 92.77 → 61.84 s | Earlier eight-position prefill vs serial |
| [ROCm Q8_0][prompt] · 0.8B, 2,042+128 | 96.98 → 67.71 s | Same prefill test; both cold warmups were slower |
| [ROCm Q4_K_M][native] · 1,120 projections | 59.46 → 24.14 ms | Summed GPU time, short state test |
| [ROCm Q8_0][native] · 1,120 projections | 59.23 → 50.35 ms | Same test; excludes activation work |
| [CUDA BF16][warploads] · 0.8B, 1,022+3 | 300.55 → 296.53 ms | Time to first token, warp loads |
| [CPU UD-Q4_K_XL][dispatch-q4] · Qwen4-35B-A3B, 2,083 inputs | 446.1–448.4 → 263.8–264.6 s | Cross-tile expert dispatch, session setup to first readout. Full-request time down about 38% in both orders; feedback slightly slower |
| [CPU UD-Q4_K_XL][retained-q4] · Qwen4-35B-A3B, 27 inputs through stop | 4.6–12.5% less time | Standalone opt-in readout, exact logits; 12% fewer logical feedback reads, +443 MB reserved, higher physical reads |
| [CPU Q4_K_M decode][cpu-single-reader] · 0.8B, 8,192 inputs | 75.64 / 88.21 → 40.09 / 40.83 ms per step | Four cores, 64 greedy steps. Shared attention plus one pool entry per token. Haswell-only llama.cpp still faster at 27.20 / 27.25 ms |
| [CPU Q4_K_M][cpu-q4-feedback] · 0.8B, 1,024 to 16,389 inputs | 10.6–27.5% less prefill time than Haswell-only llama.cpp | Both orders on four cores. Single-token decode lost in both orders at every length; prefill gains do not imply faster generation |
| [CPU Q8_0][cpu-channel-waves] · 0.8B, 8,192 / 16,389 inputs | 46.38 / 105.23 s, then 42.49 / 105.40 s | One group per worker uses full channels. Long beat Haswell-only by 15.7% and 8.8%; first order overlapped other work. Schedule unchanged at 8K on four workers |
| [CPU Q8_0][cpu-score-rows] · 0.8B, 8,192 / 16,389 inputs | 40.91 / 117.28 s, then 53.35 / 119.90 s | Reuse score rows across batches. At 16K, QK setup fell 13.93 → 3.39 ms. Split 8K vs Haswell-only, lost Long by 2.2% and 1.9% under varying load |
| [CPU Q8_0][cpu-waves] · 0.8B, 8,192 / 16,389 inputs | 40.73 / 104.30 s, then 42.73 / 107.36 s | Worker waves and score reuse. Faster than Haswell-only in both orders at these lengths. Load varied; no consistent scaling lead. Packing V stayed off |
| [CPU Q8_0][cpu-pv-scaling] · 0.8B, 8,192 / 16,389 inputs | 50.03 / 120.87 s, then 51.65 / 127.87 s | Four readers per value panel. Split vs prior Rust at both lengths under varying load. Against Haswell-only, split 8K and lost Long by 11.4% and 2.0% |
| [CPU Q8_0][cpu-kv-groups] · 0.8B, 8,192 / 16,389 inputs | 41.58 / 109.49 s, then 42.41 / 156.87 s | Direct prefill on four cores. Faster than Haswell-only in both 8K runs. Long split under varying load. No repeatable wall-time win over balanced pairs alone |
| [CPU Q8_0][cpu-locality] · 0.8B, 1,024 / 2,053 / 8,192 inputs | 4.27 / 8.71 / 43.50 s | Mean direct prefill on four cores. Paired softmax and PV, aligned keys and sums. Against Haswell-only: split 1K and 8K, 3.5% less time at 2K (both orders faster) |
| [CPU Q8_0][cpu-workers] · 0.8B, 1,024 / 2,053 / 8,192 inputs | 60–72% fewer voluntary switches | Overlap direct tiles and run recurrent heads through the layer span. Faster than prior Rust in both 1K and 2K orders; slower at 8K under varying load. Haswell-only won both 8K runs |
| [CPU Q8_0][cpu-small] · 0.8B, 1,024 / 2,053 / 8,192 inputs | 34.4% / 34.4% / 18.5% less time | Eight-input stripes vs four inputs. Mean direct prefill on four cores; vs Haswell-only llama.cpp 1K mixed, 2K 5.1% less time, 8K 9.6% more |
| [CPU Q4_K_M][cpu-causal] · 0.8B, 1,024 / 2,053 / 8,192 inputs | 7.3% / 9.1% / 5.2% less time than Haswell-only llama.cpp | Paired value panels and score reuse. Mean direct prefill, both orders on four cores; 32.90 vs 34.71 s at 8K |
| [CPU Q4_K_M][cpu-extended] · 0.8B, 8,192 inputs | 48.34 → 37.21 s | Shared key blocks, wide PV and fixed affine bands vs `0d29d0d0`. Mean direct prefill, both orders on four cores; Haswell-only llama.cpp 34.08 s |
| [CPU Q4_K_M][cpu-k16] · 0.8B, 1,024 / 2,053 inputs | 7.4% / 10.2% less time | Sixteen-token affine K, blocked stores, activation packing and GDN validation vs `139f9aca`. Mean direct prefill, four orders on four cores |
| [CPU Q4_K_M][cpu-panels] · 0.8B, 1,024 / 2,053 inputs | 7.5% / 6.0% less time | Attention panels, validation and Q6_K stripes vs paired affine stripes |
| [CPU Q4_K_M][cpu-affine-stripes] · 0.8B, 1,024 / 2,053 inputs | 19.5% / 8.3% less time | Striped affine K and parallel convolution vs widened spans on four cores |
| [CPU Q4_K_M][cpu-spans] · 0.8B, 1,024 / 2,053 inputs | 30.3% / 40.5% less time | Widened layer spans and parallel heads/queries. Mean direct prefill, two orders on four cores |
| [CPU Q4_K_M][cpu] · 0.8B | 263.41 → 85.25 ms | Median short forward, SIMD |
| [CPU Q4_K_M][cpu-grouped] · 0.8B, 2,053 inputs | 38.97–43.95 → 24.71–24.96 s | Grouped attention and validation, direct prefill in both orders |
| [CPU Q8_0][cpu-grouped] · 0.8B, 2,053 inputs | 43.71–44.81 → 28.79–29.49 s | Same comparison; exact Rust logits and state on both files |
| [CPU Q4_K_M][cpu-medium] · 0.8B, 2,053 inputs | 84.07 → 35.98 s | Earlier direct prefill through first logits, separate runs; llama.cpp 7.05 s |
| [CPU Q8_0][cpu-medium] · 0.8B, 2,053 inputs | 105.36 → 40.75 s | Same protocol; llama.cpp 8.65 s. Earlier ReferenceV1 outputs differed on both files |

[Workload comparisons][baseline] include losses. Do not compare different rows
as throughput. Update the affected row with each kernel or selector change;
link measurements before raising a rating. Group specializations by operation.

[fp-prefill]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-cpu-prefill--24-dec
[fp-window]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-qkv-and-eight-position-attention--26-dec
[fp-host]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#host-admission--16-dec
[extent]: ../.agents/plans/model-execution/evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md#extent-manifest-preflight
[fp-attention]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-cpu-attention--20-dec
[fp-order]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-replay-and-recovery--16-dec
[fp-state]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-context-and-state-fit--16-dec
[retained-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-cpu-readout
[dispatch-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#cross-tile-expert-dispatch
[dispatch-q8]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#concurrent-2k-q8-conversations
[split]: ../.agents/plans/model-execution/evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md
[prompt-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-prompt-batches
[ple-dot]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#corrected-short-cpu-traces
[dots-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#ggml-projection-corrections
[logical-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#logical-ggml-prefill
[routed-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#routed-expert-scales
[dense-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-dense-projections
[gathers-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-prompt-gathers
[ple-scale]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#scaled-lookup
[ple]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#source-and-lookup-controls
[qsa]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#causal-indexer
[streams]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#residual-streams-and-experts
[walk]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#transactional-text-traversal
[native-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-token-protocol
[state-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-state-admission
[pair-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#paired-cache-snapshots
[utf8-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-text-streaming
[generate-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-cpu-generation
[worker-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#generation-across-worker-yields
[prepare-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-cpu-preparation
[sdk-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-task-lifecycle
[stop-q8]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-text-composition
[sdk-q8]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-private-sdk
[batch-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#full-batch-retained-prefill
[stop-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#framed-natural-stop
[scheduled-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-scheduler-composition
[resume-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#resumable-prompt-ingestion
[sparse-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#multi-batch-sparse-continuation
[scaled]: ../.agents/plans/model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md
[hashes]: ../.agents/plans/model-execution/evidence/ROCM_HIP_LAUNCH_HASHES_2026-12-14.md
[grids]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md
[q5]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_Q5_2026-12-14.md
[ternary]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_TERNARY_2026-12-14.md
[matrix]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_MATRIX_2026-12-14.md
[position]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_PROMPT_ROWS_2026-12-14.md
[columns]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_GDN_2026-12-14.md
[ordered]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_ORDERED_F32_2026-12-14.md
[direct]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_DIRECT_ATTENTION_2026-12-14.md
[prompt]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_PREFILL_2026-12-14.md
[native]: ../.agents/plans/model-execution/evidence/ROCM_PACKED_ROWS_2026-12-14.md
[bf]: ../.agents/plans/model-execution/evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md
[gg]: ../.agents/plans/model-execution/evidence/ROCM_RESIDENT_GGUF_2026-12-14.md
[fp]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md
[vk]: ../.agents/plans/platform-and-release/TODO.md#dynamic-musl-vulkan-distributions
[serve]: OPENAI.md#start-a-local-server
[embed]: ../crates/zerogravity-gpu/src/embedding.rs
[float]: ../crates/zerogravity-gpu/src/source_arithmetic.rs
[fixed]: ../crates/zerogravity-cpu/src/numerics/
[hip]: ../crates/zerogravity-gpu/src/hip/
[cuda]: ../crates/zerogravity-gpu/src/cuda/bf16_gemm/
[formats]: ../.agents/plans/pipeline-composition/FORMATS.md
[cpuq]: ../crates/zerogravity-cpu/src/source/quantization.rs
[gpuq]: ../crates/zerogravity-gpu/src/quantization/
[pack]: ../crates/zerogravity-gpu/src/quantization/activation_fused.rs
[rows]: ../crates/zerogravity-gpu/src/hip/packed_rows.hip
[cpu-pv]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-values
[cpu-paired-pv]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-sibling-kv-reuse--20-dec
[cpu-kv-check]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#immutable-cpu-kv-validation--19-dec
[cpu-ggml]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#ggml-cpu-default
[cpu-grouped]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-grouped-attention
[cpu-stripes]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#packed-cpu-projections
[cpu-medium]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#tuned-cpu-comparison
[cpu-gdn]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-recurrent-state-passes--18-dec
[cpu-heads]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-gdn-heads
[cpu-pack]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q8_0-tiles-and-activation-packing--20-dec
[cpu-k-sums]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q8_k-correction-reuse--21-dec
[cpu-q6-scales]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q6_k-scale-reuse--21-dec
[cpu-shared-k]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-shared-q8_k-projections--21-dec
[cpu-streaming]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-streaming-packed-readout--21-dec
[cpu-small-four]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-shared-small-block-projections--21-dec
[cpu-affine-scales]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-packed-affine-k-scales--21-dec
[cpu-narrow-k]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-packed-sibling-rows--22-dec
[cpu-mid-k]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-mid-width-k-rows--22-dec
[cpu-append]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-exclusive-kv-append--22-dec
[cpu-finite]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-serial-finite-checks--22-dec
[cpu-attention-checks]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-validation--22-dec
[cpu-siblings]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-sibling-gemv--21-dec
[cpu-state-checks]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-recurrent-validation--21-dec
[cpu-gdn-columns]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-private-gdn-columns--22-dec
[cpu-conv-proposal]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-convolution-proposals--22-dec
[cpu-grouped-rms]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-grouped-rms--22-dec
[cpu-private-gdn]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-private-recurrent-proposals--21-dec
[cpu-decode-heads]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-decode-head-scheduling--21-dec
[cpu-single-reader]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-single-reader-attention--21-dec
[cpu-head-softmax]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-whole-head-softmax--21-dec
[cpu-pv-pairs]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-paired-pv-lane-updates--21-dec
[cpu-stream-qk]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-streaming-paired-qk--21-dec
[cpu-q4-feedback]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-q4_k_m-prefill-and-feedback--21-dec
[cpu-channel-waves]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-value-channel-waves--21-dec
[cpu-score-rows]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-score-rows--21-dec
[cpu-waves]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-worker-waves--21-dec
[cpu-pv-scaling]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-value-panels-and-scaling--20-dec
[cpu-kv-groups]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#dense-cpu-kv-groups--20-dec
[cpu-readers]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#dense-cpu-reader-sizing--20-dec
[cpu-locality]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-locality--20-dec
[cpu-workers]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-worker-balance--20-dec
[cpu-direct-qk]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-direct-causal-scores--20-dec
[cpu-small]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-small-block-stripes--20-dec
[cpu-causal]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-causal-value-panels--20-dec
[cpu-extended]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-extended-prefill--20-dec
[cpu-final-attn]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-final-attention-crop--20-dec
[cpu-k16]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-sixteen-token-affine-k--20-dec
[cpu-panels]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-panels-and-q6_k-stripes--20-dec
[cpu-paired-stripes]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-paired-stripes-and-parallel-rows--20-dec
[cpu-affine-stripes]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-striped-affine-k-and-causal-convolution--20-dec
[cpu-spans]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-causal-prefill-spans--19-dec
[cpu-batch]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-prompt-batches
[cpu-mm]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#native-cpu-matrix-prefill
[cpu-float]: ../crates/zerogravity-cpu/src/source/quantization/avx2/float.rs
[cpu-k8]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-affine-k-slab-metadata--18-dec
[cpu-mv]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-matrix-vector-decode
[cpu-input]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-gguf-input-reuse
[simd]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md
[low]: ../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md
[attention]: ../crates/zerogravity-gpu/src/source_attention/
[flash]: ../crates/zerogravity-gpu/src/attention_provider.rs
[gdn]: ../crates/zerogravity-gpu/src/source_gdn/
[gemma]: ../crates/zerogravity-model-gemma4/src/text.rs
[moe]: ../crates/zerogravity-cpu/src/reference_text/moe.rs
[greedy]: ../crates/zerogravity-gpu/src/resident_greedy.rs
[batch]: ../crates/zerogravity-gpu/src/resident_program/batch.rs
[program]: ../crates/zerogravity-gpu/src/resident_program.rs
[checks]: ../crates/zerogravity-gpu/src/program_kernels.rs
[state]: ../crates/zerogravity-gpu/src/resident_state_transport.rs
[history]: ../.agents/plans/model-execution/evidence/PERFORMANCE_HISTORY.md
[decode]: ../.agents/plans/model-execution/evidence/PERFORMANCE_HISTORY.md#10-dec--x2-07-automatic-c8-paging-and-batched-direct-decode
[tiles]: ../.agents/plans/model-execution/evidence/PERFORMANCE_HISTORY.md#7-dec--x2-rocm-vectorized-full-k-projection-tiles
[prefill]: ../.agents/plans/model-execution/evidence/PERFORMANCE_HISTORY.md#10-dec--x2-07-r512-direct-paged-prefill-and-exact-projection-tails
[reuse]: ../.agents/docs/CURRENT_BASELINE.md#native-hip-prefix-retention
[warploads]: ../.agents/plans/model-execution/evidence/PERFORMANCE_HISTORY.md#warp-loads-for-32-row-projection-tiles
[tiers]: ../.agents/plans/memory-and-streaming/LOCAL_PREFIX_TIERS.md
[parity]: ../.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md
[encoder]: ../crates/zerogravity-cpu/src/ops/encoder.rs
[audio]: ../crates/zerogravity-cpu/src/ops/audio.rs
[cpu]: ../.agents/plans/model-execution/evidence/CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md
[baseline]: ../.agents/docs/CURRENT_BASELINE.md
