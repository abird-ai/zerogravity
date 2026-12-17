# Exact execution and speculative verification

Author: GPT-6
Owner: @pvl

Reduce work for one unpredictable token first. Independently amortize the
remaining work over verified continuations. Keep one Rust mathematical engine
and one publication path. Delivery order lives in the [queue](../TODO.md).
[Optimization](TODO.md#exact-algebraic-execution) owns reduction and selection.
[Serving](../serving-and-speculation/TODO.md#exact-speculative-baseline) owns
verification and proposers. This is a design, with no new qualified routes.

## Reference and observable results

Compare to ordinary **K=0** execution on the same authenticated original
Qwen3.5 BF16 source, tokenizer, input IDs, positions, context grant, initial
state, numerical profile, backend, kernel arithmetic and generation settings.
Start with an admitted 0.8B or 2B CPU route. Record which profile actually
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

## Exact algebraic reduction

### First experiment — remove repeated work within one projection

Trace the output projection and one high-traffic internal projection under the
actual CPU profile. For the Torch AVX2 route inspect
[the ordered dot](../../../crates/zerogravity-cpu/src/numerics/torch_cpu/projection.rs).
It accumulates 64 input positions across eight registers of eight lanes per
aligned block, then reduces registers and lanes with separate tails. Model the
executed arithmetic, including the initial accumulator and final BF16 rounding.
Use the corresponding implementation for other profiles.

* Count identical ordered FMA prefixes across output rows at the **same**
  input coordinates and lane within a bounded tile. Example: rows sharing
  weights at offsets i and i+64 can share the first two accumulator steps
  when both start from the same bits. After divergence, a matching suffix
  does not imply a matching accumulator. Never replace an FMA by a rounded
  product plus an add. Confirm equal keys with exact operands.
* Compare lane reuse against whole-vector reuse. Count viable vector
  instructions saved after gathers, permutations, broadcasts, live ranges,
  metadata and cache traffic. Preserve output IDs, access validation and
  the reference reduction tree. Limit reuse to this invocation and identical
  activation bits. Use dense execution for uncommon patterns and tails.
* Estimate an optimistic ceiling using measured projection time and realistic
  tile-local reuse before writing a kernel. Random dense weights may share
  almost nothing profitable. If so, move directly to the next reduction.
  Never alter weights to create duplicates. Keep the original dense control.
* Extend to repeated pure ForwardPlan values with identical operands,
  arithmetic, layout and immutable versions. Reject crossings of mutable
  state, visibility, observation, fault or completion boundaries. Measure
  saved operations separately from saved loads and launch fusion.

### Second experiment — avoid calculating losing vocabulary rows

Use the exact terminal hidden vector h. Start with an exact incumbent from
a small set of rows. A predictor may suggest rows but cannot exclude any.
Prepare a cheap approximation B of output weights W with conservative
residual norms per row and input group. For each row i use

    upper_i = approx_i + sum_g(norm_up(W_ig - B_ig) * norm_up(h_g))
                       + arithmetic_error_i

Enclose approximation arithmetic, metadata rounding, reference accumulation
and output casting with outward rounding for the selected implementation.
Bound intermediate overflow and the final finite check for every skipped row.
If a bound is unavailable, nonfinite or too loose, run the original row.
Initially prune only for a strict upper bound below the exact incumbent.
Evaluate all ties and survivors in reference arithmetic. Preserve the
[greedy reducer](../../../crates/zerogravity-core/src/numerics.rs) and
[device packet semantics](../../../crates/zerogravity-gpu/src/resident_program/bf16_greedy/kernels.rs).
Never confuse finite numeric order with F32 total ordering.

First measure exclusion with optimistic bounds on real hidden states. Then
measure safe bounds including their own bandwidth and fallback. If the
residual norm is too loose, test grouped refinement or abandon this selector.
No pruning for full logits, logprobs, sampling or unaccounted processors.
An exact winner cannot justify approximate hidden or recurrent state.

**BF16 CPU candidate.** Reuse the GGML Q4_0 dot with its actual Q8_0 input
`h_q`. Admit the immutable Q4 proxy `B` beside the original `W` and bound
each row with upward norms of `W`, `B`, and `W-B`. From the approximate score
add `norm(W-B) * norm(h) + norm(B) * norm(h-h_q)`, plus rounding error for
both executed trees and an underflow allowance. Check absolute intermediate
bounds separately so exclusion cannot hide a nonfinite result. Round the
upper endpoint outward to F32, then through the original monotone BF16
cast before the strict comparison. Start from an exact dot of the proxy's
best row; replay survivors in original order/arithmetic with lowest-ID
numeric ties. Derive the input error from the actual Q8 codes and half
scales in a maintained implementation. Refuse the shortcut or use dense
readout before publication if the profile, environment, or bound is unproved.

### Broaden successful reductions

* For full outputs, explore early completion only where **all** allowable
  reference results round to the same payload with the same error behavior.
  Prove the actual floating-point sequence, including tails. Refine uncertain
  lanes or evaluate them densely. Keep local bounds out of subsequent layers
  unless their complete effect has been established.
* Separately measure a reversible BF16 layout with common exponent bits,
  exception payload and raw tiles. Round-trip every bit pattern, reconstruct
  before the original arithmetic and count offsets and padding. Tied lookup
  must remain addressable. Compare cold fit, streamed and resident execution.
  This is a bandwidth control. Only fewer executed operations count as an
  algebraic reduction.
* Port surviving primitives to HIP on X2 and CUDA on A1 when authorized.
  Preserve the backend's own arithmetic, group compatible tiles and inspect
  actual register pressure, occupancy, bytes and completion. Never assume the
  CPU proof covers tensor-core accumulation. Vulkan follows its own eligibility.

## Speculation as an independent consumer

[Serving design](../serving-and-speculation/README.md#target-verified-decoding)
defines the transaction. Keep ordinary K=0, exact reduction alone, speculation
alone and their combination independently selectable for qualification.
A rejected speculative branch can waste work but cannot authorize approximate
committed state. Apply the same strict projection to verification only after
checking causal shape and arithmetic. Apply terminal pruning only to eligible
greedy positions. No draft score, confidence or measured acceptance substitutes
for a bound. A weak predictor must leave the single-token gain intact.

## Measurement and decisions

Reuse [serving workloads](../../../tools/serve-workloads/README.md), original
source replay and existing backend checks. Start with a direct projection and
a complete K=0 decode. Compare one implementation change at a time, then the
four combinations above with matched inputs, source, output contract, cache,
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
