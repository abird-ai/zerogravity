# Plan queue

Owner: @pvl — serialized integration.
Updated: 29 December 2026.

[Current handoff](../docs/CURRENT_HANDOFF.md) ·
[Full implementation plan](FULL_IMPLEMENTATION_PLAN.md#delivery-order) ·
[Plan conventions](README.md).

**Stage 3a — native quantized execution.** Shared foundations, UX-11D
and PS-F1/F2/F3 are accepted within scope. AXERA Qwen3.5 2B NVFP4
matched Haswell on direct CPU and [private SDK delivery through 16K](model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#private-axera-cpu-serving).
[Published GGUF F8_E4M3](model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#published-gguf-f8_e4m3)
matched GGML on CPU tensors only. No scaled product or device route.
Preserve independent quantized work and compare completed paths early.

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
**Stage 3b — X2 gfx1151 BF16 resumed.** Compare and optimize real
workloads against vLLM. Serialize builds and model runs. Linux x86-64
ROCm first, then CUDA, Vulkan and optional compiled providers.

Active entries are in delivery order within their priority; correctness
and common-authority prerequisites apply to the affected consumer.
Independent ready lanes can proceed under explicit ownership and
resource coordination. Maintain existing desktop foundations; defer
additional desktop feature parity. No new P0 incident or owner assignment.

## Active

- [~] P1 model-execution — @pvl — private FP8 CPU 2.5K delivery at 1.5 GiB, 8K and concurrent 2K delivered at 2 GiB; no public routing; fresh 8K GDN and genuine 2B NVFP4 CPU parity checked; wider source/context and backend coverage; Qwen4 Q4/Q8 greedy CPU and private SDK checked, public eligibility open — [TODO](model-execution/TODO.md#execution-foundations)
- [~] P1 cpu-gpu-optimization — @pvl — exact BF16 head and prefill controls; preserve shared kernels and matched comparisons — [TODO](cpu-gpu-optimization/TODO.md#exact-algebraic-execution)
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
