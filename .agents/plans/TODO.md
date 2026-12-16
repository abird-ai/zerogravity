# Plan queue

Owner: @pvl — serialized integration.
Updated: 16 December 2026.

[Current handoff](../docs/CURRENT_HANDOFF.md) ·
[Full implementation plan](FULL_IMPLEMENTATION_PLAN.md#delivery-order) ·
[Plan conventions](README.md).

**Delivery priority:** qualified shared foundations, UX-11D and
PS-F1/F2/F3 are accepted. Linux x86-64 ROCm first, CUDA next, Vulkan
then optional compiled providers. User-selected lane: shared native quantized
execution, upstream kernels first. Resolve correctness and complete
execution foundations before collective tuning. Take only obvious,
high-impact performance opportunities in the meantime.
H8g direct export screen accepted for measured opt-in HIP scopes. Independent tier eviction stays open; the separate kernel
campaign remains parked at `6a0bf4eb`. No default change.

Active entries are in delivery order within their priority; correctness
and common-authority prerequisites apply to the affected consumer.
Independent ready lanes can proceed under explicit ownership and
resource coordination. Maintain existing desktop foundations; defer
additional desktop feature parity. No new P0 incident or owner assignment.

## Active

- [~] P1 model-execution — @pvl — Qwen3.5 CPU GGUF default matched llama.cpp in all four original cases. Qwen4-35B-A3B Q4 matched fresh sparse prefill and decode through 2,090 on X2 CPU. Q4 and Q8 matched Haswell through stop on the native frame. Private SDK: retained Q4 and streamed Q8 passed at 3 GiB. Surogate FP8 matched ordered CPU logits and sampled state through 1,156 consumed IDs. **Next:** FP8 host state admission — [TODO](model-execution/TODO.md#quantized-execution--13-dec)
- [~] P1 serving-and-speculation — @pvl — after H8g: independent tier eviction — [TODO](serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention)
- [~] P1 memory-and-streaming — @pvl — physical backing and tier policy consumer; elastic/resident/streamed expansion stays open — [TODO](memory-and-streaming/TODO.md)
- [~] P1 numerics-and-context — @pvl — exact and declared native source correctness, context/replay/independent-reference prerequisites for affected consumers — [TODO](numerics-and-context/TODO.md)
- [~] P1 cpu-gpu-optimization — @pvl — support source-correct execution; defer wider tuning — [TODO](cpu-gpu-optimization/TODO.md#quantized-rocm-and-qwen4-35b-a3b)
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
