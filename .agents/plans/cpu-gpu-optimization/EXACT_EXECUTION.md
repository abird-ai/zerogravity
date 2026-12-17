# Exact algebraic execution on the ordinary target

Author: GPT-6
Owner: @pvl

**Deferred until manual selection.** Optimize ordinary K=0 execution on
unpredictable input. Keep one Rust mathematical engine
and one publication path. Delivery order lives in the [queue](../TODO.md).
[Optimization](TODO.md#exact-algebraic-execution) owns reduction and selection.
[Serving](../serving-and-speculation/TODO.md#exact-speculative-baseline) owns
verification and proposers. This is a design, with no new qualified routes.

## Reference and observable results

Compare to ordinary **K=0** execution on the same authenticated original
Qwen3.5 BF16 source, tokenizer, input IDs, positions, context grant, initial
state, numerical profile, backend, kernel arithmetic and generation settings.
Start with the checked indexed 0.8B CPU diagnostic. Record which profile actually
ran. A GGUF, FP8 or lossy derivative cannot be the BF16 oracle. A different
device, reduction tree, prefill partition or batch shape needs its own
equivalence analysis. Cross-device agreement is a separate claim.

| Contract | Permitted shortcut | Required observable result |
| --- | --- | --- |
| Strict | Reuse identical operations or reconstruct exact operands | Every requested logit bit, reference errors, all committed state contents and frontiers, output IDs, stop reason and sampler progression match K=0 |
| Greedy decision | Skip proven losing rows at a terminal readout | Same finite check, lowest ID on numeric ties, original winning value bits, flags, stop and continuation state. Only when no omitted score is observable |
| Seeded replay | Predict privately and compare against each ordinary target draw | Same selected IDs, processor state, random draws consumed and resulting continuation for the same seed and sampler state |
| Distribution only | Ordinary speculative rejection sampling with corrected rejection distribution | Separate statistical contract. Ineligible for seeded replay or strict claims |

Strict qualification compares full logits even when the product emits tokens.
Compare logical state bytes at matching consumed frontiers, including recurrent
and convolution history. Physical page IDs can differ. Check alias isolation
and subsequent decoding independently. Real-number identities, tolerances,
matching text, sampled agreement and lossless storage alone cannot authorize
a rewrite. Preserve nonfinite failures, signed zeros, subnormals, rounding,
contraction, tails and exception policy. Use the original implementation on
any unproved case before publication. Device faults follow existing fences
and quarantine, never a speculative retry through an uncertain completion.

## Integration boundaries

| Existing owner | Extension |
| --- | --- |
| [Qwen forward](../../../crates/zerogravity-model-qwen35/src/forward.rs) and model source | Keep roles, tied embeddings, GDN, RoPE, legal observations and trained MTP interpretation here. Expose the same projection and output requirement to both modes |
| [Core numerics](../../../crates/zerogravity-core/src/numerics.rs) and [optimization](../../../crates/zerogravity-core/src/optimization.rs) | Select a qualified implementation for a known arithmetic and output contract at preparation. Capability, physical admission and source authority remain independent |
| Artifacts and shared CPU/GPU operators | Authenticated windows feed optional prepared layouts. Operators own vectorization, conservative bounds, raw fallback and native kernels. No model names in dispatch |
| Engine, TaskCoordinator and [Qwen execution](../../../crates/zerogravity/src/builtins/text/qwen_source/execute.rs) | Choose bounded work within existing fair scheduling. Keep predictions private. Sole session authority publishes validated state, then exposes committed output |
| ResourceArbiter and backend leases | Charge simultaneous source, packed bytes, metadata, rollback, correction, scratch and outstanding readers. Hold storage until actual completion, including canceled and rejected work |

Use the existing ForwardPlan and operator lowering. Specialize a real consumer
before extracting a shared primitive. No new model format, optimizer IR,
general search service, scheduler or public precision switch. Prepared data
is disposable and bound to source tensor, layout, arithmetic and backend ABI.
Share immutable data only within existing identities and scopes. Include
construction time, duplicate residency and break-even request count in costs.

## Implementation guide for a manual start

**Parked until the user explicitly selects this work.** This section gives
the local order within the research effort. It does not select the next
repository task, authorize new sources or devices, change the BF16 campaign
hold or alter defaults. Read the [owner results](TODO.md#exact-algebraic-execution)
before writing code. Use current main on L5. No proposer, verifier, extra
model, MTP state, public route, GGUF milestone or device port is required.

**Question.** For one ordinary, possibly unpredictable token, which reference
operations or reads can we remove while retaining identical dense logits and
committed state? Measure this first. A separate greedy consumer may require
only the exact winner. Keep three accounting columns for executed arithmetic,
bytes fetched and bytes retained. Storage reduction, fewer calls and faster
speculative bursts do not demonstrate a faster ordinary step.

### Starting point and exclusions

The current private indexed Qwen3.5 0.8B diagnostic on L5 is the smallest
real control. Reuse it before varying geometry. These observations guide
experiment choice and do not transfer to another profile automatically.

| Existing result | Consequence for a fresh implementation |
| --- | --- |
| Tied head 248,320 × 1,024 and layer-0 gate 3,584 × 1,024 | Read actual dimensions from source. The numbers describe the fixture only |
| 0.101% whole AVX2 prefix reuse in 64-row head tiles, none in the gate | Do not build a prefix dictionary for this case. Reopen only for materially different structure or execution width |
| Q4/Q8 bounds and exact survivors reduced warm greedy time. Prepared proxy costs about 146 MB | Keep compact readout explicit. Compare to compact dense as well as full logits. Count preparation and request lifetime |
| Same interval certified 0 of 248,320 full scores on both sampled frontiers | Do not apply this bound unchanged to full readout. Test a different observation boundary or tighter information first |
| Reversible tiles saved about 23% on two matrices. Staged head unpack took about 98 ms versus 15 ms dense | Keep pack/unpack as oracle. Only revisit fused consumption or a real fit/transfer boundary |
| Paired prompt traversal, state-only advance and borrowed KV already exist | Compare against the strongest compatible path. Preserve ordered GDN, causal visibility and observation boundaries. Existing BF16 last-layer K/V-only results were mixed |

### Build the ordinary control

1. Follow [repository instructions](../../../AGENTS.md) and the existing
   [real-source test](../../../crates/zerogravity-model-qwen35/tests/support/qwen_bf16.rs).
   Reuse its approved snapshot, verified index and shard leases, config and
   tokenizer. Use the existing host ledger and release checks. Never replace
   missing real weights with random data for an acceptance claim.
2. Bind `SourceWeights::prepare_verified_shards(...).materialize()` with the
   same host admission and verified entries as the fixture, propagating each
   error. Bind `CpuSource::bind`, `LayerMath::bf16_cpu_avx2_diagnostic`,
   `StateBridge::new` and two independent `coordinator_for_model` instances.
   Use the ordinary target with no MTP domain. Match template, tokenizer,
   prompt IDs, profile, input frontier, remaining context and stop IDs.
3. Use the same ordinary prefix for both arms. For decode-only comparisons
   prefill all but the final prompt ID, then feed that pending ID once.
   For prefill changes compare from empty roots through the final readout.
   At each step compare output payload and every logical domain before
   feeding back the winner. For this fixture there are 42 target domains.
   Compare stop and cap before consuming another ID. Follow with an ordinary
   decode on both arms at a legal continuation frontier.
4. Keep dense execution independently callable. A helper shared by both
   arms must not accidentally route the oracle through the candidate.
   Use existing golden arithmetic and source checks to detect common drift.
   Extend existing test support only for uncovered behavior. No production
   dependencies on the diagnostic or its schedule.

Illustrative Rust call flow with errors propagated. The two arms differ in
the selected private operator, never in the token, root or observation kind.

```rust
let math = LayerMath::bf16_cpu_avx2_diagnostic(&cpu);
let bridge = StateBridge::new(&math);
let mut task = bridge.coordinator_for_model(1)?;
bridge.prefill_diagnostic_bf16(&mut task, prefix)?;
let step = bridge.prepare_diagnostic_token_bf16(&task, pending)?;
let (id, score) = greedy_finite(step.logits())?;
let committed = step.publish(&mut task)?;
// Only now may the caller expose the result or advance feedback.
```

For compact output use `math.bind_diagnostic_greedy_head()?` with and
without `.with_proxy()?` and pass the borrowed head to
`prepare_diagnostic_greedy_token_bf16(&task, pending, &head)`. Read
`evaluated_rows()` before consuming the proposal. Compare published
little-endian u32 ID and widened score bits to the dense winner. Never
treat the eight-byte packet as the complete vocabulary.

### Arithmetic that must survive lowering

For the aligned part of the [CPU projection](../../../crates/zerogravity-cpu/src/numerics/torch_cpu/projection.rs)
let n be the input width, m=floor(n/64), r and j run from 0 through 7.
Recover each BF16 word by exact bit widening. For every output row:

    A[0,r,j] = +0.0f32
    k = 64*b + 8*r + j
    A[b+1,r,j] = RN32_fma(w[k], x[k], A[b,r,j])   for b in 0..m
    for offset in [4,2,1]:
        for r in 0..offset:
            A[r,:] = RN32(A[r,:] + A[r+offset,:])
    H(v) = ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))

Here the offset loop mutates the final bank A[m] and each H addition
rounds separately in F32. In a fresh eight-lane tail bank process each
remaining full 16-element chunk with two ordered FMAs per lane (j then
j+8). Add H(tail) to H(bank[0]) even for a zero tail. Finish scalar
leftovers in input order with the original multiply and addition. Apply
the original checked cast. Never silently change tail contraction.
The [BF16 cast](../../../crates/zerogravity-cpu/src/numerics/torch_cpu/norm.rs)
checks both input and result for finiteness. With u the F32 bits, add
0x7fff + ((u >> 16) & 1) using wrapping integer addition and clear the
low 16 bits for nearest-even. A finite F32 can overflow that cast.
Use the existing helper rather than a second rounding implementation.

For prefix reuse, start each row with its own bank. Partition rows by
identical ordered weight vectors at the same activation offsets within
a bounded tile, refining each class at every step. Share an update only
while incoming accumulator bits are equal. Count distinct vectors at each
depth versus dense issues, then include fanout, gathers, writes and lost
locality. Equal scalar components alone do not remove a vector operation.
The existing negative screen is sufficient for the current geometry.

### Lowering and API shapes

These are private sketches. Reuse current types and direct calls wherever
they already express the obligation. Do not add a strategy registry or
general interval interpreter. Keep model semantics in
[LayerMath](../../../crates/zerogravity-model-qwen35/src/reference/layer.rs),
publication in [StateBridge](../../../crates/zerogravity-model-qwen35/src/reference/state.rs)
and source arithmetic in shared operators. No dependency from a numerical
operator to proposal code. Test-only selection belongs in test support.

```rust
// Only if an operator needs a new bounded fast path.
enum Attempt<T> { Proven(T), UseReference }
struct Enclosure { lo: f64, hi: f64 } // finite, outward, ordered
fn residual_bits(dot: Enclosure, residual: f32) -> Result<Attempt<u32>>;
fn try_project_tile(
    weights: SourceTensorRef<'_>, input: &[f32], output: &mut [f32],
    scratch: &mut [u8],
) -> Result<Attempt<()>>;
```

* The caller binds source owner, tensor role and range, profile, layout,
  device, shape, observation and arithmetic once at preparation. Restrict
  the borrowed tile to that owner. Include immutable version, adapter and
  backend ABI if a prepared layout is reused. Check offsets, strides, row
  counts and byte products with checked arithmetic before access. A source
  hash alone cannot confer a live allocation or execution permit.
* Keep a single fast path inside the selected implementation. The input is
  already validated or is validated here. Output is private and disjoint.
  Scratch is caller-admitted, sized at preparation and bounded per worker.
  Return Proven only after all requested values and error obligations hold.
  On UseReference discard or fully overwrite tentative output and evaluate
  the original inputs once. Missing optional scratch may choose ordinary
  execution if admitted. Actual bad sources, stale owners, cancellation,
  malformed state and device faults remain errors. Never hide a failed
  validation behind a dense retry.
* Make uncertain work local to a tile. Count retries outside hot loops.
  Avoid per-weight dispatch, heap allocation, global locks and re-reading
  entire matrices for a handful of uncertain rows. Keep fallbacks bounded
  by the original admission. Release tentative leases before dense fallback
  unless both are charged. Never advance a root to probe a candidate.
* For production reuse, lower the demonstrated rewrite under the existing
  semantic operator and backend capability. Private reference execution,
  cold route eligibility, physical qualification and public exposure are
  separate decisions. No new user flag or change to Auto in this plan.

### First strict pass — eliminate dead arithmetic

At preparation walk backward from **all** observations. Seed liveness with
requested logits or greedy packet, every next-state domain, trace taps,
error checks, stop and feedback, and externally visible completion effects.
For an operation y = f(x), propagate demand to inputs needed by each live
output and each failure check. A data-dead output can still carry a required
error. A dead operation can disappear only when its validation is preserved
or dischargeable from the same source and profile. Start with one manually
specialized consumer rather than building a graph optimizer.

**First concrete candidate.** Inspect the actual time and allocation cost of
[QK and PV](../../../crates/zerogravity-cpu/src/ops/attention.rs) inside
`full_attention_readout`. The shared QK path returns dots d and F32 scores
s = RN32(d × scale). The BF16 caller instead needs

    b = RNbf16(d)
    score = RNbf16(RN32(b × scale))
    p = RNbf16(reference_softmax_f32(score))

The [completed QK contract](../../../crates/zerogravity-core/src/accelerator.rs)
also verifies finite d and s and the scale bits. Do not pass an empty
scores vector or weaken that contract. For a private dots-only consumer,
share the same validated dot loop, head grouping, AVX2 dispatch and source
checks. A possible signature is `source_attention_dots(region:
AttentionQkRegion<'_, impl AsRef<[f32]>>) -> Result<Vec<f32>>`.
Require finite d and prove finite scaled F32 for the actual positive
scale ≤ 1, or keep the scale check. Retain ordinary completed QK whenever
both arrays, tracing or an unsupported scale demand it. Round and scale
in place only after required checks. Keep the same head-major output,
softmax max/sum order, eight-lane padding, BF16 probability boundary,
gate and output projection. Time the removed multiply, validation and
allocation separately from the unchanged dot cost.

**Second candidate.** Audit single-row `LayerMath::project` and its callers
for repeated rounding of values already widened exactly from BF16.
For finite x with `x.to_bits() & 0xffff == 0`, RNbf16(x) has identical bits
including -0 under this profile. Reuse validated borrowed inputs only with
that provenance or a cheaper checked scan. Reject nonfinite values and
retain conversion for arbitrary F32. Preserve all intermediate casts across
SiLU, multiply, residual add and normalization. Compare allocation and
traffic savings separately from arithmetic. Skip a candidate if validation
and copying already dominate the possible saving.

**General rule.** Two expressions may share a result only for identical
operand bits or proven identical values, opcode, operand order, accumulator,
numeric profile, rounding, immutable versions, positions and observation
scope. A hash narrows candidates only. Verify equality before reuse. An
FMA prefix cannot be shared after different accumulator histories on the
strength of matching later weights. Do not move residuals through norms,
fold the BF16 scale across an earlier rounding, replace FMA with multiply
then add, or reorder a floating-point sum using real-number algebra.

### Strict reduction by certified inactivity

Work at the exact operator that consumes each value. A small magnitude,
a learned mask, an approximate zero or a low attention rank cannot authorize
a skip. Screen in existing traces or test-only instrumentation before kernel
work. Record counts at scalar, vector, contiguous cache-line and executable
tile granularity. Stop when savings disappear after grouping.

**PV after softmax.** For each query head h, time t and output coordinate c,
let g be its KV head. The actual CPU recurrence for one reduction lane is

    lane = t mod L
    a[lane,c] = RN32_fma(V[t,g,c], p[h,t], a[lane,c])

Use the original physical position even for selected views. The current
vector path has L=32 and matrix/tiled paths use 8. Confirm the active path.
For exactly zero p and finite V, the product is signed zero. If a is finite
and nonzero, the FMA leaves its bits unchanged. Under nearest-even, +0
also stays +0, but -0 plus +0 becomes +0. Conservative implementation:
skip a complete update only for validated finite V and finite lanes with
no negative zero. Otherwise run the original update. Keep original padded
zero updates and final reduction. Never compact positions or renormalize.
Existing `view_kv` can borrow bytes without validating all values. Preserve
the region's finite scan or bind a proof to the actual immutable backing.
Price that scan. A skipped multiply may save no reads. Only count a skipped
slab if no sibling query, validator or later computation still reads it.

**A stronger test for nonzero contributions.** For a finite, nonzero F32
accumulator a with finite neighbors, define in exact or conservative arithmetic

    radius(a) = min(a - prev_f32(a), next_f32(a) - a) / 2

For a correctly rounded fused step, if an upward bound on |w x| is
strictly below a downward bound on radius(a), RN32_fma(w,x,a) equals a.
For a run of updates on a single lane, induction holds when **every**
step meets that test against the unchanged a. This test is invalid for
a separately rounded multiply followed by add without a new error bound.
Decline zeros, boundary values, unverified FP controls and equality.
Use exact power-of-two exponents or directed bounds. At a binade boundary
the smaller spacing matters. Example: a=1 has predecessor distance 2^-24
and successor distance 2^-23, so the symmetric strict threshold is 2^-25.

Test maxima of |V| over immutable position/channel tiles and maxima of
|p| over the same positions against the minimum safe lane radius. Apply
only to affected lanes with no other interleaved writes, with the same
ordering for each head. For projections, use weight maxima per contiguous
input/output tile and activation maxima for the same input segment.
With a 64-stride dot the first aligned block starts at +0 and takes the
ordinary path. A lane mask that still issues the full vector instruction
saves no arithmetic. Estimate the ideal bound-hit rate offline first.
If useful, bind maxima conservatively at preparation or immutable KV append,
charge metadata and retain it only for its true backing lifetime. No
per-token rebuild of historical summaries. Never assume FTZ or DAZ.

### Strict reduction at an observable rounding boundary

Test whether a value can be proved **after** the consumer's rounding.
This is distinct from proving a raw logit. For the indexed BF16 FFN use
the actual operation order in `ffn_at`. Write B for the profile's checked
BF16 cast, F for the original F32 operation and D for the ordered dot:

    g = B(D(W_gate, norm))
    u = B(D(W_up, norm))
    z = B(F(B(silu(g)) × u))
    d_i = B(D(W_down[i], z))
    y_i = B(F(residual_i + d_i))

Consider only an unobserved d with no required trace of the intermediate.
Suppose the original accumulated F32 dot lies in [l,u] and every operation
has a proven finite result. The endpoint map

    Y(t) = B(RN32(residual_i + B(t)))

is monotone numerically under the checked profile. Round the lower endpoint
down and upper endpoint up to enclose the actual F32 dot. Apply the exact
reference endpoint operations. If both endpoint payloads agree and no
signed-zero ambiguity or hidden failure is possible, y_i is fixed. Start
by falling back for any zero endpoint or interval crossing a zero where a
sign could matter. Otherwise replay that row exactly. Do not substitute
the resulting y for a requested d. If tracing, preserve the full path.

**Feasibility before engineering.** On real z and residuals capture the
reference dot and output. With a proposed conservative error radius E,
test the map at d_raw ± E for a diagnostic centered on the true dot.
For a rigorous impossibility screen, compute the full contiguous preimage
width of the target output by binary search in ordered finite F32 keys
on each safe monotone segment. If no valid enclosing interval of the
proposed width fits, reject it. A centered miss alone is not a proof that
another center fails. Never use the exact answer as an online predictor.
Then test actual cheap centers and conservative bounds. Compare against
the original projection with residual, including all failed refinements.
Do not reuse the ≤2,048-column head constants on the 3,584-wide down
projection. Derive the real error path or use a different bound.

**Tighter partial evaluation.** For groups g of still unread weights,
a real-arithmetic residual enclosure is

    R = sum_g ||w_g||₂,up × ||x_g||₂,up

Do not equate a real-valued tail bound with an F32 guarantee. Maintain
the actual vector of partial lane accumulators. For each lane bound the
remaining absolute products by R_lane, include the existing |a_lane|,
and account for all remaining FMA roundings. For m normal finite rounds
with unit roundoff u32=2^-24 and m u32 < 1, a starting envelope is

    gamma_m = (m u32) / (1 - m u32)
    error_lane <= gamma_m (|a_lane| + R_lane) + underflow_allowance
    lane_interval = a_lane ± (R_lane + error_lane)

For gradual underflow, an additive allowance at least m × 2^-149 /
(1 - m u32) covers propagated per-step absolute rounding for this FMA
chain with unit coefficient on the accumulator. Recheck if the recurrence
changes. Validate absence of overflow at every step. Combine lane intervals
through the same register, horizontal and tail tree with outward rounding
at every node, then apply the checked observation map. Start with direct
interval propagation as a slow test oracle. Never extrapolate a scalar
bound across different reductions. On failure resume with intact original
accumulators or recompute the untouched row. If the certificate needs a
second full scan, treat it as a correctness control only.

### Greedy exclusion and multi-resolution access

The current [CPU head](../../../crates/zerogravity-cpu/src/source/greedy.rs)
already implements the single-proxy case. Let W_i be an original row, B_i
its decoded Q4_0 approximation, h the true activation, q the **actual**
Q8_0 reconstruction and s_i the executed proxy score. In real arithmetic

    W_i h - B_i q = (W_i - B_i) h + B_i (h - q)
    E_data = ||W_i - B_i||₂ ||h||₂ + ||B_i||₂ ||h - q||₂
    E_total = E_data + E_target_tree + E_proxy_tree + E_metadata

Bound both arithmetic trees, all scale rounding and possible underflow.
Use conservative F64 construction, upward norms, actual scales/codes,
validated FP settings on all workers and overflow guards. The existing
`can_skip` uses the local width and alignment assumptions, F32 error
allowance, norm padding and outward upper endpoint. Keep its contract.
The exact seed is the dense dot of the approximate winner. Skip only
when B(upper_i) < exact_best. Replay equal endpoints, preserve original
token IDs and return original winner bits. Never allow a nonfinite row
to disappear. Example: a best score 8.0 and upper 7.999 can round to the
same BF16 value. Comparing before the cast would lose an earlier tied ID.

If greedy work is selected separately, optimize total traffic rather than
only survivor count. A cheaper first pass may use smaller code widths or
a subset of groups plus certified remainder norms. Refine ambiguous rows
with the established proxy, then replay original rows. For disjoint groups
replace each norm product by the sum of group products with directed
bounds. Include metadata cost. If only a page-level upper is available,
use the maximum row upper, never an average. A heuristic may order pages,
but cannot discard one. Reuse the immutable source and exact fallback.
No heuristic clipping, learned exclusion or probability cutoff.

    expected_bytes = index + base + f1 × refinement + f2 × original
    break_even_decisions = setup_time / (dense_step - candidate_step)

Fractions f1 and f2 are unconditional **bytes touched** fractions at the
relevant access granularity. Include repeated reads, allocator and cache
costs separately. A nonpositive denominator has no time break-even.
Measure cold, warm, reuse count, pressure fallback and net fit. Keeping
the original plus a sidecar can increase resident memory despite lower
read traffic. Only consider top-k once requested: maintain k exact
incumbents, compare with the kth score after the final cast, replay ties
and preserve order. Full normalizers and arbitrary processors still
require the full observation contract.

### Reversible storage and fused consumption

Use [bf16_tile](../../../crates/zerogravity-artifacts/src/codecs/bf16_tile.rs).
Its 64 little-endian words coincide with one aligned CPU dot iteration.
The packed layout uses two header bytes, 64 sign/fraction bytes, 32 delta
bytes and e exceptional exponents. Base is max(0, max_exp - 14). Delta
15 consumes the next exception in logical word order. Base 255 marks a
129-byte raw tile. Otherwise length is 98+e with e ≤ 30. Reconstruct

    E_i = delta_i == 15 ? exception[rank_before_i] : base + delta_i
    word_i = ((sign_fraction_i & 128) << 8) | (E_i << 7)
             | (sign_fraction_i & 127)
    weight_i = f32::from_bits(u32::from(word_i) << 16)

For a fused attempt, validate row extent, offsets, escape count, base,
raw tag, consumed bytes and tail shape before trusting a prepared view.
Use the existing scalar unpack as the test oracle. Split common no-escape
tiles from exceptional and raw paths without changing logical iteration.
Decode bounded vectors directly into the same lanes, advance one tile
and update the original FMA registers. Preserve independent accumulators
for paired inputs. Keep nonaligned tails in original form. Avoid expanding
a whole row or building another model source. Reject malformed data before
publication. A source change invalidates the prepared view.

Report payload plus row offsets, alignment and exceptional bytes. For T
tiles, sum actual lengths plus tail bytes and index. Compare measured
unpack cost with bytes_saved / effective_bandwidth in the same regime.
Check decode throughput and register spills. A packed copy alongside a
required full tied embedding may save no capacity. Only claim displacement
when the original backing actually releases or remains outside that tier.
Keep random tied-row lookup and ordinary source validation available.
Device packing may differ but must reproduce every original bit before
the backend's existing math. Retain the codec if a particular selector loses.

### Further candidates and rejection rules

* Dictionary and compiler reuse: identical complete rows with the same
  input and profile may share a dot and scatter original IDs. For partial
  rows key by initial accumulator, exact positions and operation order.
  Count metadata, gather and scatter. Reject approximate matches, sign
  folding across asymmetric rounding and re-associated partial sums.
* Delta, low-rank and transform ideas are eligible as reversible transport
  only if reconstruction is bitwise, or as approximants inside a proved
  enclosure. Factoring Wx into A(Bx) ordinarily changes rounding. Changing
  the model, accepting bounded quality loss or using other tokens' outputs
  without a complete identity check falls outside this work.
* Queries sharing a KV head may share loads with independent lane arrays.
  Existing QK already groups keys in blocks of 16. Compare PV and KV
  access to that baseline. Keep causal position, padding and per-head
  reductions intact. Quantized attention, top-page selection and replacing
  values by means are ineligible without a proof of the actual observation.
* If sparse skips fail, prioritize reducing repeated arithmetic and dead
  intermediate values. Count an avoided allocation or a fused load as
  such. Never relabel a bandwidth-only improvement as algebraic work.
* On authorized HIP/X2 or CUDA/A1 ports, start with the selected backend's
  own K=0 control. Inspect reduction, conversion, tensor-core behavior,
  tile layout, resource lifetime and occupancy. Masked instructions count
  as executed when the wave still issues them. Test full, partial and
  rejected tiles before adoption. Vulkan has independent eligibility.
  No new physical execution authorization follows from this document.

## Validation recipe

Extend the smallest affected arithmetic tests and the existing real-source
fixture. On L5 use the repository root development shell, ordinary warm
target and current isolation instructions in AGENTS.md. The following is
the focused Cargo payload for the existing real control, **inside** the
approved private-network harness. Run when implementing a relevant change.

```sh
cargo test --release -p zerogravity-model-qwen35 \
  --features cpu,source-binding,text --test qwen_original_owned -- \
  qwen_bf16::original_bf16_k0_and_ordered_verification_replay_exactly \
  --ignored --exact
```

The existing combined fixture also exercises private verifier cases.
Reuse its K=0 section. If isolating timings, separate setup from the
timed loop in test support. No positive acceptance, trained MTP data,
or speculation result is needed to qualify an ordinary-only operator.
Confirm the selected case actually ran. Missing input or zero matching
tests is unmeasured. Use the existing full implementation gate at batch
acceptance and the applicable source/physical checks under repo policy.

| Risk | Smallest useful comparison |
| --- | --- |
| Reduction drift | Compare F32 bits before BF16 and requested outputs after it. Use existing projection tail widths around 8/16/64, cancellation-heavy inputs and FMA-sensitive cases |
| Invalid certificate | Compare each excluded group against dense in test mode, including exact threshold, one ULP either side, subnormal, zero signs, opposite signs, maximum finite, overflow, NaN/Inf refusal and tied lower ID |
| Wrong observations | Exercise full, compact, trace and state-only consumers separately. Force uncertainty and check fallback. Compare next ordinary logits after the candidate |
| Incorrect history | Empty or short legal prefix, lane boundaries, unequal heads and causal lengths, aligned borrow and unaligned fallback. Compare all domain bytes and consumed frontier |
| Resource or publication leak | Source mismatch, pressure with a sibling, cancellation, stale epoch, failed retry and successful retry. Check no early output, unchanged prior root and actual lease retirement |
| Codec corruption | All BF16 words, escapes, raw tile, truncation, bogus offsets and a nonaligned tail. Keep transport validity separate from mathematical finite checks |

When a mismatch occurs, locate the first consumed position, layer, role,
row and differing bits. Re-run that existing traced consumer with the
same input. Separate wrong arithmetic, missing obligations and ownership
faults. Disable the affected selector until explained. An empirical match
supports a proof but cannot replace the argument for all admitted inputs.

## Speculation as an independent consumer

[Serving design](../serving-and-speculation/README.md#target-verified-decoding)
defines the later transaction. No verifier or draft state belongs in the
ordinary path. Keep ordinary K=0, exact reduction alone, speculation
alone and their combination independently selectable for qualification.
A rejected speculative branch can waste work but cannot authorize approximate
committed state. Apply the same strict projection to verification only after
checking causal shape and arithmetic. Apply terminal pruning only to eligible
greedy positions. No draft score, confidence or measured acceptance substitutes
for a bound. A weak predictor must leave the single-token gain intact.

## Measurement and decisions

Reuse [serving workloads](../../../tools/serve-workloads/README.md), original
source replay and existing backend checks. Start with a direct projection and
a complete K=0 decode. Compare dense and candidate alone. Only on a later
combined investigation compare all four arms with matched inputs, source, output contract, cache,
concurrency and fit. Include unpredictable text and repeated code or editing.
Use 1K/2K first and 8K/16K for scaling, then admitted 32K/64K when relevant.
Respect natural EOS. Micro/Short diagnose overhead. Compare matched vLLM
early where possible, keeping external speed distinct from internal exactness.

Report committed tokens/s, TTFT, ITL tails, prefill, peak host/device bytes,
actual bytes read where measurable, operations saved, fallback and overhead.
For fraction f of ordinary latency affected and local speedup s, estimate
the full ceiling as 1 / (1 - f + f/s) before added overhead. Distinguish
capacity wins from resident wins and verification amortization from algebra.
Keep repeatable net wins for eligible regimes, narrow or disable losing
selectors, retain useful shared primitives and move on. No universal percentage
gate. Reuse tests and record concise outcomes in the owner TODOs only.
