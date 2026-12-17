# Plan queue

Owner: @pvl — serialized integration.
Updated: 17 December 2026.

[Current handoff](../docs/CURRENT_HANDOFF.md) ·
[Full implementation plan](FULL_IMPLEMENTATION_PLAN.md#delivery-order) ·
[Plan conventions](README.md).

**Stage 3a — native quantized execution.** Shared foundations, UX-11D
and PS-F1/F2/F3 are accepted within scope. Scaled GGUF projections are bound in CPU
model plans. Genuine checkpoint qualification remains source-dependent.
Preserve independent quantized work and compare completed paths early.

**Next for exact inference.** Measure [exact algebraic reduction](cpu-gpu-optimization/TODO.md#exact-algebraic-execution)
against the admitted BF16 control. The [private ordered suffix baseline](serving-and-speculation/TODO.md#exact-speculative-baseline)
is checked. Prioritize reduction before broader drafting or tuning.
Scaled GGUF sources, MTP weights, GPU work and wider parity remain
independent.

Independent GPU/RAM/SSD eviction is parked after H8g. No default change.
The separate BF16 campaign remains parked at `6a0bf4eb`. Later parity
work: Linux x86-64 ROCm, CUDA, Vulkan, then optional compiled providers.

Active entries are in delivery order within their priority; correctness
and common-authority prerequisites apply to the affected consumer.
Independent ready lanes can proceed under explicit ownership and
resource coordination. Maintain existing desktop foundations; defer
additional desktop feature parity. No new P0 incident or owner assignment.

## Active

- [~] P1 cpu-gpu-optimization — @pvl — K=0 control and ordered suffix checked; next exact algebraic reduction. Preserve shared kernels and matched comparisons — [TODO](cpu-gpu-optimization/TODO.md#exact-algebraic-execution)
- [~] P1 serving-and-speculation — @pvl — private ordered verifier and suffix checked; causal verification, other proposers, batching, tier policy and multi-model lifecycle remain — [TODO](serving-and-speculation/TODO.md#exact-speculative-baseline)
- [~] P1 model-execution — @pvl — scaled GGUF, FP8 integration, context and backend coverage; Qwen4 Q4/Q8 greedy CPU and private SDK checked, public eligibility open — [TODO](model-execution/TODO.md#execution-foundations)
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
