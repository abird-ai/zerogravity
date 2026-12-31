# Plan queue

Owner: @pvl — serialized integration.
Updated: 31 December 2026.

[Current handoff](../docs/CURRENT_HANDOFF.md) ·
[Full implementation plan](FULL_IMPLEMENTATION_PLAN.md#delivery-order) ·
[Plan conventions](README.md).

**Stage 3a/3b — matched comparisons and shared optimization.** Track the
[Qwen CPU and ROCm target](FULL_IMPLEMENTATION_PLAN.md#qwen-cpu-and-rocm-performance-target)
across the [40 combinations](model-execution/TODO.md#qwen-execution-matrix).
[Ordinary CPU and ROCm](serving-and-speculation/TODO.md#serving-and-speculation)
served both Qwen3.5 sizes in Q8, Q4, Q2 and Q1. One-bit answers were poor.
On gfx1151, 0.8B Q1_0 reached 16,640 positions. Q4_K_M served 16,389
inputs at both sizes. 0.8B Q8_0 generated 513 tokens on CPU and ROCm.
27B GGUF UD-IQ1_M and UD-IQ2_XXS passed short CPU `run` and CPU/ROCm
`serve` checks. Linux CPU and ROCm `serve` also ran cached 27B UD-Q4_K_M
and Q8_0 via [verified windows](memory-and-streaming/TODO.md#memory-and-streaming)
at 4 GiB host. [Product `run` and `serve`](serving-and-speculation/TODO.md#serving-and-speculation)
passed on all three indexed CPU originals and all five Qwen4 weight
families on CPU and explicit ROCm at 4 GiB host. All 16 [tested GGUFs](../../docs/CLI.md#running-gguf-on-linux-cpu-and-rocm)
also ran through the CLI on both backends. **40/40 have `run` and `serve`
on specific sources.** Deliver new routes through ordinary clients
in the implementation phase, not as a later registration task.
Qwen4 runs forward arithmetic on HIP,
including n-gram lookup and GDN coefficients, with [shared device weights](memory-and-streaming/TODO.md#memory-and-streaming),
host-managed intermediates, unplaced windows and publication. [Q8 CPU state](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-independent-sparse-sessions)
matched independent Haswell sessions through 2,084. [Q4 HIP](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q4-sparse-hip-continuation)
computed 2,051 positions in bounded segments independently of CPU
Reference. Exact state, rollback, sparse selection and both readouts
matched through 2,053. All five passed
[private HIP scheduling](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-private-scheduled-hip-delivery),
peer cancellation and loopback HTTP. Two concurrent public requests passed
on each indexed CPU original and Qwen4 Q4 ROCm. The smaller originals also
passed queue overflow, disconnect and SDK stream resume. All six GGUFs
per small size served 16K+ on CPU and gfx1151. On 16,389 engineering
inputs Q8_0 delivered 128 tokens at 0.8B on both backends; at 2B it
delivered 32 on CPU and eight on gfx1151.
At 27B cached Q4 and Q8
and both IQ files handled queue overflow and stream cancellation on both
backends. At 4 GiB, Q4 admitted two 8K CPU sessions. With 16K slots
both cached files admitted one, refused a second and recovered.
Q4 CPU also completed 211+2 and 37+8 separately.
On gfx1151 all four 27B GGUFs published paired decode in
mixed waves: Q4 and both IQ files served 1,028+64, Q8 257+4 (`stop`).
Q8 also matched isolated 231+32 under queue and disconnect pressure.
2B Q8 also paired rows with 2,048+56. The 27B BF16 ROCm mixed wave
included 1,028+64 and actual fused pairs and a triple. Both smaller
indexed CPU originals shared FFN and output projections across unequal
histories during mixed serving with 1,028+64. Both completed 8,193+32
alone at 6 GiB. At 27B
mixed Torch CPU served 17+2 alone and 8+2 with queued 5+2, overload
and cancellation, at 4 GiB. Qwen4 Q4
served 641+2 under pressure and 1,046+2 alone on CPU and 37+8 and
113+2 on ROCm. [One uncached ROCm request](../docs/CURRENT_BASELINE.md#hip-window-weight-placement)
completed 2,082+8. At 32K ROCm capacity (not prompt length), 33+2 and 5+2
survived overload and two disconnects. Multi-row expert and recurrent
normalization intermediates stay on device.
[Independent checks](model-execution/TODO.md#execution-foundations):
27B mixed Torch matched HF AVX2 through two complete CPU prompt
windows (state at 8 and 16, state and all logits at 17 and 18).
Poor one-bit replies reproduced in llama.cpp. The selected sources have
ordinary implementations and representative numerical, context, mixed
serving and recovery checks. [Large GGUF comparisons](../docs/CURRENT_BASELINE.md#large-gguf-serving-on-x2)
reached 2K+32 on all eight ROCm files and both 27B CPU IQ files, all
behind llama.cpp. Compare actual completed workloads, not route counts
or admitted capacity. Keep unmeasured lengths, external
provider gaps, fit limits and quality exceptions explicit.

**Private exact inference.** [Indexed 2B CPU replay](model-execution/TODO.md#execution-foundations)
matched eight independent greedy decisions; compact verification and
trained K=1 replay matched the internal target. Original indexed 0.8B
[K=1 MTP](serving-and-speculation/TODO.md#exact-speculative-baseline) is
bit-exact at the target. Decode took 10.3% less time in the 2K cell with
high acceptance, but the matched 24-decision requests lost end-to-end.
Preserve the trained proposer and
[qualified reductions](cpu-gpu-optimization/TODO.md#exact-algebraic-execution)
without a default change. Wider sources, F8_E4M3 model execution and
physical backends remain independent qualifications.

Independent GPU/RAM/SSD eviction is parked after H8g. No default change.
Serialize builds, acquisitions and model runs. Compare every prompt
length and concurrency against its matched upstream;
missing cases stay open. Linux CPU/ROCm first, then CUDA, Vulkan and
optional compiled providers.

Active entries are in delivery order within their priority; correctness
and common-authority prerequisites apply to the affected consumer.
Independent ready lanes can proceed under explicit ownership and
resource coordination. Maintain existing desktop foundations; defer
additional desktop feature parity. No new P0 incident or owner assignment.

## Active

- [~] P1 model-execution — @pvl — complete native Qwen execution, correctness and public eligibility across CPU and ROCm — [TODO](model-execution/TODO.md#qwen-execution-matrix)
- [~] P1 cpu-gpu-optimization — @pvl — shared packed and BF16 execution, native MoE primitives and cross-backend reuse — [TODO](cpu-gpu-optimization/TODO.md#cross-backend-optimization-reuse)
- [~] P1 serving-and-speculation — @pvl — private ordered/paired verification and trained K=1 MTP checked; other profiles, sampled replay and wider serving remain — [TODO](serving-and-speculation/TODO.md#exact-speculative-baseline)
- [~] P1 memory-and-streaming — @pvl — FP8 diagnostic host leases checked; elastic residency and streaming remain open — [TODO](memory-and-streaming/TODO.md)
- [~] P1 numerics-and-context — @pvl — preserve qualified GGUF and ordered FP8 controls; independent quality, context and replay where coverage changes — [TODO](numerics-and-context/TODO.md)
- [~] P1 pipeline-composition — @pvl — accepted shared foundations; close concrete region/assembly/provider and task consumers — [TODO](pipeline-composition/TODO.md)
- [ ] P1 programmable-service — @pvl — PS foundations accepted; independent SDK/MCP/attachment/authoring/continuation extensions — [TODO](programmable-service/TODO.md)
- [~] P1 cli-device-routing — @pvl — maintain native product/control/source/device boundaries; remaining UX and route scopes — [TODO](cli-device-routing/TODO.md)
- [~] P2 model-acquisition — @pvl — authenticated source/cache and finite provider/loader gaps — [TODO](model-acquisition/TODO.md)
- [~] P2 platform-and-release — @pvl — maintain existing desktop artifacts and Linux dependencies; later platform, compiled-provider and release gates — [TODO](platform-and-release/TODO.md)

## Icebox

- [ ] multimodal — [TODO](multimodal/TODO.md)
- [ ] distributed-execution — [TODO](distributed-execution/TODO.md)

## Closed — accepted bounded scope

- [x] fabric-vnext-transition — `8c43844`, CUDA repair `8d761c4` — [acceptance and delegated E01–E10 expansion](fabric-vnext-transition/TODO.md)
- [x] populated-hip-serving — `8ffb5113` — [closed qualified scope](../archive/2026-q4/plans/populated-hip-serving/TODO.md)
- [x] accepted-baseline — historical approval `6d74f76` — 2026-10-18 — [retained record](../archive/2026-q4/RETIRED_CONTEXT.md#accepted-baseline-and-original-status)
- [x] handoff-cleanup — historical approval `bfe672c` — 2026-10-18 — [retired context](../archive/2026-q4/RETIRED_CONTEXT.md)
- [x] historical-records — `9239719` — 2026-10-18 — [retired context](../archive/2026-q4/RETIRED_CONTEXT.md)

[Fabric vNext design](fabric-vnext/README.md) is a technical reference
for the accepted transition and its delegated extension scopes, not a
second active migration queue. All previously deferred work stays in
its owner; no closure is inferred from the new index.
