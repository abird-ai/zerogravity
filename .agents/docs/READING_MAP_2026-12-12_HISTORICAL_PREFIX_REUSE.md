# ZeroGravity — complete retained-record reading map (12 Dec 2026)

Inspected snapshot: `bc1a38b6a8d1247a1ea736c7f8f2fb51dada90a9`.
Previous map snapshot `4a5c7c66`. Accompanies the
[authoritative new master](FULL_COMPREHENSIVE_HANDOFF_2026-12-12_HISTORICAL_PREFIX_REUSE.md)
and [complete new interval](ROCM_PREFIX_RETENTION_HISTORY_AND_OPEN_WORK_2026-12-12.md).

Read in master §1 order, not solely table order. Every tracked path
under .agents at the inspected snapshot appears exactly once below,
including live docs, plans, approved quarter archive, residual
research/provenance and all retained evidence. Root AGENTS, user-owned
README, public engineering/workload text and visual records also
appear. No original record has been moved, removed or copied into a
second archive. Every one of the previous 487 tracked .agents paths
survives, plus 9 additional paths = 496. This is navigation and a
preservation check, not a new acceptance gate or proof of having
read every file.

Read actual current documents. Snapshot line ranges refer to the
inspected commit; subsequent live pointer changes can shift counts.
For exact historical bytes use git show <snapshot>:<path> without
changing checkout. A large range 1–N means bounded consecutive reads,
normally <=400 lines (less for long lines/output limits), verify
line boundaries, truncation and EOF. Keep a compact reading cursor
with completed actual ranges and next missing range across windows.
Do not replace original specifications and decisions with this list.
Prior archival orientation remains incomplete. See master §3.2 for
the earlier unrecovered design records.

All historical NEXT_AGENT files, archive recipes, diagnostic patches,
and dated pending-work snapshots are historical context, not new
commands or authorizations. Inspect actual relevant evidence when
reproducing a result; never blindly apply a historical overlay or
execute a recipe. The live TODO remains the single checklist.

## New documents introduced by this handoff (post-snapshot)

- [Authoritative comprehensive master](FULL_COMPREHENSIVE_HANDOFF_2026-12-12_HISTORICAL_PREFIX_REUSE.md), §§0–9.
- [Complete interval and numerical witness](ROCM_PREFIX_RETENTION_HISTORY_AND_OPEN_WORK_2026-12-12.md), §§A–I.
- [Standalone next-agent prompt](NEXT_AGENT_2026-12-12_HISTORICAL_PREFIX_REUSE.md).
- This reading map.

These four files are in addition to the snapshot inventory, not
counted twice. Read all four and the actual documents linked below.


## Original operating rules

1 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[AGENTS.md](../../AGENTS.md)|434|1–400, 401–434|

## Live docs — architecture, masters, decisions and history

106 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md)|274|1–274|
|[.agents/docs/ASYNC_RESOURCE_COMMAND_IR.md](ASYNC_RESOURCE_COMMAND_IR.md)|226|1–226|
|[.agents/docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md](COMPOSITION_AND_EXTENSION_CONTRACTS.md)|323|1–323|
|[.agents/docs/COST_MODEL_AND_AUTOTUNING.md](COST_MODEL_AND_AUTOTUNING.md)|219|1–219|
|[.agents/docs/CURRENT_BASELINE.md](CURRENT_BASELINE.md)|11265|1–11265 in <=400-line reads|
|[.agents/docs/CURRENT_HANDOFF.md](CURRENT_HANDOFF.md)|8634|1–8634 in <=400-line reads|
|[.agents/docs/DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md)|131|1–131|
|[.agents/docs/DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)|7795|1–7795 in <=400-line reads|
|[.agents/docs/DEVICE_KERNEL_AND_CODEGEN.md](DEVICE_KERNEL_AND_CODEGEN.md)|176|1–176|
|[.agents/docs/DISTRIBUTED_PARALLELISM.md](DISTRIBUTED_PARALLELISM.md)|57|1–57|
|[.agents/docs/DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md)|297|1–297|
|[.agents/docs/ENGINE_CORE_EXECUTION_AND_PROTOCOL.md](ENGINE_CORE_EXECUTION_AND_PROTOCOL.md)|215|1–215|
|[.agents/docs/EXAMPLE_EXECUTION_TRACES.md](EXAMPLE_EXECUTION_TRACES.md)|159|1–159|
|[.agents/docs/EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md)|190|1–190|
|[.agents/docs/FORMATS_QUANTIZATION_AND_LOADING.md](FORMATS_QUANTIZATION_AND_LOADING.md)|138|1–138|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)|900|1–400, 401–800, 801–900|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)|1181|1–400, 401–800, 801–1181|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)|959|1–400, 401–800, 801–959|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md)|329|1–329|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md)|515|1–400, 401–515|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md)|613|1–400, 401–613|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md)|704|1–400, 401–704|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md)|680|1–400, 401–680|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)|652|1–400, 401–652|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md)|863|1–400, 401–800, 801–863|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md)|1161|1–400, 401–800, 801–1161|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md)|879|1–400, 401–800, 801–879|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md)|973|1–400, 401–800, 801–973|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-11_EXTENDED_AND_PREFILL.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-11_EXTENDED_AND_PREFILL.md)|823|1–400, 401–800, 801–823|
|[.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-11_PREFIX_REUSE_AND_RETENTION.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-11_PREFIX_REUSE_AND_RETENTION.md)|578|1–400, 401–578|
|[.agents/docs/GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md)|192|1–192|
|[.agents/docs/HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md)|204|1–204|
|[.agents/docs/HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md)|274|1–274|
|[.agents/docs/INVARIANTS_AND_FAILURE_SEMANTICS.md](INVARIANTS_AND_FAILURE_SEMANTICS.md)|158|1–158|
|[.agents/docs/JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md)|233|1–233|
|[.agents/docs/LINUX_DEV_NODE_SELECTORS_2026-10-25.md](LINUX_DEV_NODE_SELECTORS_2026-10-25.md)|21|1–21|
|[.agents/docs/MEMORY_RESIDENCY_AND_IO.md](MEMORY_RESIDENCY_AND_IO.md)|260|1–260|
|[.agents/docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md)|246|1–246|
|[.agents/docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md)|324|1–324|
|[.agents/docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md](MODEL_SEMANTICS_AND_COMPATIBILITY.md)|192|1–192|
|[.agents/docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md)|183|1–183|
|[.agents/docs/NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md](NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md)|72|1–72|
|[.agents/docs/NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md)|121|1–121|
|[.agents/docs/NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md](NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md)|89|1–89|
|[.agents/docs/NEXT_AGENT_2026-12-06_CACHED_DECODE.md](NEXT_AGENT_2026-12-06_CACHED_DECODE.md)|7|1–7|
|[.agents/docs/NEXT_AGENT_2026-12-07_STAGGERED_KV.md](NEXT_AGENT_2026-12-07_STAGGERED_KV.md)|11|1–11|
|[.agents/docs/NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md](NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md)|82|1–82|
|[.agents/docs/NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md](NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md)|118|1–118|
|[.agents/docs/NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md](NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md)|89|1–89|
|[.agents/docs/NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md](NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md)|111|1–111|
|[.agents/docs/NEXT_AGENT_2026-12-09_KV_STORAGE.md](NEXT_AGENT_2026-12-09_KV_STORAGE.md)|80|1–80|
|[.agents/docs/NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md](NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md)|105|1–105|
|[.agents/docs/NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md](NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md)|106|1–106|
|[.agents/docs/NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md](NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md)|108|1–108|
|[.agents/docs/NEXT_AGENT_2026-12-11_EXTENDED_AND_PREFILL.md](NEXT_AGENT_2026-12-11_EXTENDED_AND_PREFILL.md)|122|1–122|
|[.agents/docs/NEXT_AGENT_2026-12-11_PREFIX_REUSE_AND_RETENTION.md](NEXT_AGENT_2026-12-11_PREFIX_REUSE_AND_RETENTION.md)|144|1–144|
|[.agents/docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)|239|1–239|
|[.agents/docs/NUMERICS_QUALITY_AND_BENCHMARKS.md](NUMERICS_QUALITY_AND_BENCHMARKS.md)|308|1–308|
|[.agents/docs/OPERATOR_AND_FUSION_CATALOG.md](OPERATOR_AND_FUSION_CATALOG.md)|193|1–193|
|[.agents/docs/ORIGINAL_DECISION_REGISTER_2026-10-17.md](ORIGINAL_DECISION_REGISTER_2026-10-17.md)|431|1–400, 401–431|
|[.agents/docs/PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)|182|1–182|
|[.agents/docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md](PERFORMANCE_HYPOTHESES_AND_RISKS.md)|147|1–147|
|[.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)|256|1–256|
|[.agents/docs/PLAN-CONTINUATION-2026-12-11.md](PLAN-CONTINUATION-2026-12-11.md)|216|1–216|
|[.agents/docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)|151|1–151|
|[.agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)|5121|1–5121 in <=400-line reads|
|[.agents/docs/READING_MAP_2026-12-11_PREFIX_REUSE_AND_RETENTION.md](READING_MAP_2026-12-11_PREFIX_REUSE_AND_RETENTION.md)|742|1–400, 401–742|
|[.agents/docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)|366|1–366|
|[.agents/docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)|396|1–396|
|[.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)|139|1–139|
|[.agents/docs/ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md](ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md)|149|1–149|
|[.agents/docs/ROCM_BRANCH_FRONTIER_REUSE_2026-12-12.md](ROCM_BRANCH_FRONTIER_REUSE_2026-12-12.md)|160|1–160|
|[.agents/docs/ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md)|256|1–256|
|[.agents/docs/ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md)|543|1–400, 401–543|
|[.agents/docs/ROCM_COLD_PREFIX_PRODUCTION_2026-12-12.md](ROCM_COLD_PREFIX_PRODUCTION_2026-12-12.md)|198|1–198|
|[.agents/docs/ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md)|1040|1–400, 401–800, 801–1040|
|[.agents/docs/ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md)|277|1–277|
|[.agents/docs/ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md](ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md)|965|1–400, 401–800, 801–965|
|[.agents/docs/ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md](ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md)|778|1–400, 401–778|
|[.agents/docs/ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md](ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md)|167|1–167|
|[.agents/docs/ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md)|1881|1–1881 in <=400-line reads|
|[.agents/docs/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md)|596|1–400, 401–596|
|[.agents/docs/ROCM_PARITY_ARCHITECTURE_2026-12-09.md](ROCM_PARITY_ARCHITECTURE_2026-12-09.md)|171|1–171|
|[.agents/docs/ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md)|585|1–400, 401–585|
|[.agents/docs/ROCM_PRACTICAL_PREFIX_RETENTION_BASELINE_2026-12-12.md](ROCM_PRACTICAL_PREFIX_RETENTION_BASELINE_2026-12-12.md)|182|1–182|
|[.agents/docs/ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md)|947|1–400, 401–800, 801–947|
|[.agents/docs/ROCM_PREFIX_REUSE_HISTORY_AND_OPEN_WORK_2026-12-11.md](ROCM_PREFIX_REUSE_HISTORY_AND_OPEN_WORK_2026-12-11.md)|487|1–400, 401–487|
|[.agents/docs/ROCM_PREFIX_SHAPE_ATTRIBUTION_2026-12-12.md](ROCM_PREFIX_SHAPE_ATTRIBUTION_2026-12-12.md)|204|1–204|
|[.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md)|1193|1–400, 401–800, 801–1193|
|[.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md](ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md)|178|1–178|
|[.agents/docs/ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md)|437|1–400, 401–437|
|[.agents/docs/ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md)|875|1–400, 401–800, 801–875|
|[.agents/docs/RUNTIME_SERVING_AND_UX.md](RUNTIME_SERVING_AND_UX.md)|149|1–149|
|[.agents/docs/RUST_WORKSPACE_AND_ENGINEERING.md](RUST_WORKSPACE_AND_ENGINEERING.md)|233|1–233|
|[.agents/docs/SCHEDULER_BATCHING_AND_SPECULATION.md](SCHEDULER_BATCHING_AND_SPECULATION.md)|241|1–241|
|[.agents/docs/SECURITY_AND_RELIABILITY.md](SECURITY_AND_RELIABILITY.md)|174|1–174|
|[.agents/docs/SEMANTIC_IR_AND_COMPILER.md](SEMANTIC_IR_AND_COMPILER.md)|262|1–262|
|[.agents/docs/STATE_CACHE_AND_TRANSACTIONS.md](STATE_CACHE_AND_TRANSACTIONS.md)|238|1–238|
|[.agents/docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md)|213|1–213|
|[.agents/docs/TERMINOLOGY.md](TERMINOLOGY.md)|127|1–127|
|[.agents/docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md)|252|1–252|
|[.agents/docs/UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md)|250|1–250|
|[.agents/docs/UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md)|305|1–305|
|[.agents/docs/VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md)|219|1–219|
|[.agents/docs/VISION_SCOPE_AND_PRINCIPLES.md](VISION_SCOPE_AND_PRINCIPLES.md)|128|1–128|
|[.agents/docs/ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md)|244|1–244|

## Live plans — root and delivery

12 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/CURRENT_STATUS_AND_TRACKING.md](../plans/CURRENT_STATUS_AND_TRACKING.md)|327|1–327|
|[.agents/plans/EXPERIMENT_PROGRAM.md](../plans/EXPERIMENT_PROGRAM.md)|379|1–379|
|[.agents/plans/FULL_IMPLEMENTATION_PLAN.md](../plans/FULL_IMPLEMENTATION_PLAN.md)|1257|1–400, 401–800, 801–1200, 1201–1257|
|[.agents/plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)|178|1–178|
|[.agents/plans/IMPLEMENTATION_ROADMAP.md](../plans/IMPLEMENTATION_ROADMAP.md)|383|1–383|
|[.agents/plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md)|182|1–182|
|[.agents/plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md)|219|1–219|
|[.agents/plans/README.md](../plans/README.md)|102|1–102|
|[.agents/plans/RELEASE_ACCEPTANCE_GATES.md](../plans/RELEASE_ACCEPTANCE_GATES.md)|201|1–201|
|[.agents/plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md)|125|1–125|
|[.agents/plans/TODO.md](../plans/TODO.md)|766|1–400, 401–766|
|[.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md)|402|1–400, 401–402|

## Live plans — cli-device-routing

2 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/cli-device-routing/README.md](../plans/cli-device-routing/README.md)|712|1–400, 401–712|
|[.agents/plans/cli-device-routing/TODO.md](../plans/cli-device-routing/TODO.md)|877|1–400, 401–800, 801–877|

## Live plans — cli-ux

3 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)|180|1–180|
|[.agents/plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md)|3994|1–3994 in <=400-line reads|
|[.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)|918|1–400, 401–800, 801–918|

## Live plans — cpu-gpu-optimization

11 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md](../plans/cpu-gpu-optimization/BACKEND_PARITY.md)|161|1–161|
|[.agents/plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md](../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)|112|1–112|
|[.agents/plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md)|1394|1–400, 401–800, 801–1200, 1201–1394|
|[.agents/plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md)|236|1–236|
|[.agents/plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md](../plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md)|377|1–377|
|[.agents/plans/cpu-gpu-optimization/TODO.md](../plans/cpu-gpu-optimization/TODO.md)|1783|1–1783 in <=400-line reads|
|[.agents/plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md](../plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md)|176|1–176|
|[.agents/plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md](../plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md)|237|1–237|
|[.agents/plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md](../plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md)|176|1–176|
|[.agents/plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md](../plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md)|135|1–135|
|[.agents/plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md](../plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md)|40|1–40|

## Live plans — distributed-execution

3 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/distributed-execution/TODO.md](../plans/distributed-execution/TODO.md)|53|1–53|
|[.agents/plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md](../plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md)|62|1–62|
|[.agents/plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md](../plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md)|155|1–155|

## Live plans — fabric-vnext

7 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md)|205|1–205|
|[.agents/plans/fabric-vnext/HANDOFF.md](../plans/fabric-vnext/HANDOFF.md)|79|1–79|
|[.agents/plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md)|430|1–400, 401–430|
|[.agents/plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)|552|1–400, 401–552|
|[.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)|337|1–337|
|[.agents/plans/fabric-vnext/README.md](../plans/fabric-vnext/README.md)|367|1–367|
|[.agents/plans/fabric-vnext/TODO.md](../plans/fabric-vnext/TODO.md)|84|1–84|

## Live plans — fabric-vnext-transition

12 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md)|291|1–291|
|[.agents/plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md](../plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md)|389|1–389|
|[.agents/plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md](../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md)|131|1–131|
|[.agents/plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md)|314|1–314|
|[.agents/plans/fabric-vnext-transition/HANDOFF.md](../plans/fabric-vnext-transition/HANDOFF.md)|123|1–123|
|[.agents/plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md](../plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md)|243|1–243|
|[.agents/plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md](../plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md)|177|1–177|
|[.agents/plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md](../plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md)|196|1–196|
|[.agents/plans/fabric-vnext-transition/README.md](../plans/fabric-vnext-transition/README.md)|196|1–196|
|[.agents/plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md)|168|1–168|
|[.agents/plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md](../plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md)|130|1–130|
|[.agents/plans/fabric-vnext-transition/TODO.md](../plans/fabric-vnext-transition/TODO.md)|736|1–400, 401–736|

## Live plans — memory-and-streaming

5 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)|510|1–400, 401–510|
|[.agents/plans/memory-and-streaming/README.md](../plans/memory-and-streaming/README.md)|53|1–53|
|[.agents/plans/memory-and-streaming/TODO.md](../plans/memory-and-streaming/TODO.md)|589|1–400, 401–589|
|[.agents/plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md](../plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md)|151|1–151|
|[.agents/plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md](../plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md)|174|1–174|

## Live plans — model-acquisition

4 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/model-acquisition/README.md](../plans/model-acquisition/README.md)|1416|1–400, 401–800, 801–1200, 1201–1416|
|[.agents/plans/model-acquisition/TODO.md](../plans/model-acquisition/TODO.md)|477|1–400, 401–477|
|[.agents/plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md](../plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md)|116|1–116|
|[.agents/plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md](../plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md)|83|1–83|

## Live plans — model-execution

3 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/model-execution/README.md](../plans/model-execution/README.md)|469|1–400, 401–469|
|[.agents/plans/model-execution/TODO.md](../plans/model-execution/TODO.md)|7280|1–7280 in <=400-line reads|
|[.agents/plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md](../plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md)|39|1–39|

## Live plans — multimodal

11 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/multimodal/TODO.md](../plans/multimodal/TODO.md)|73|1–73|
|[.agents/plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md](../plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md)|156|1–156|
|[.agents/plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md](../plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md)|277|1–277|
|[.agents/plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md](../plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md)|167|1–167|
|[.agents/plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md](../plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md)|160|1–160|
|[.agents/plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md](../plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md)|157|1–157|
|[.agents/plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md](../plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md)|192|1–192|
|[.agents/plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md](../plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md)|198|1–198|
|[.agents/plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md](../plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md)|192|1–192|
|[.agents/plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md](../plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md)|206|1–206|
|[.agents/plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md](../plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md)|209|1–209|

## Live plans — numerics-and-context

3 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md)|638|1–400, 401–638|
|[.agents/plans/numerics-and-context/CORRECTNESS_POLICY.md](../plans/numerics-and-context/CORRECTNESS_POLICY.md)|110|1–110|
|[.agents/plans/numerics-and-context/TODO.md](../plans/numerics-and-context/TODO.md)|1554|1–400, 401–800, 801–1200, 1201–1554|

## Live plans — pipeline-composition

7 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/pipeline-composition/FORMATS.md](../plans/pipeline-composition/FORMATS.md)|91|1–91|
|[.agents/plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)|167|1–167|
|[.agents/plans/pipeline-composition/README.md](../plans/pipeline-composition/README.md)|737|1–400, 401–737|
|[.agents/plans/pipeline-composition/REGIONS_AND_PROFILES.md](../plans/pipeline-composition/REGIONS_AND_PROFILES.md)|747|1–400, 401–747|
|[.agents/plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md)|848|1–400, 401–800, 801–848|
|[.agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md)|228|1–228|
|[.agents/plans/pipeline-composition/TODO.md](../plans/pipeline-composition/TODO.md)|1224|1–400, 401–800, 801–1200, 1201–1224|

## Live plans — platform-and-release

1 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/platform-and-release/TODO.md](../plans/platform-and-release/TODO.md)|888|1–400, 401–800, 801–888|

## Live plans — programmable-service

6 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/programmable-service/API_AND_PROTOCOLS.md](../plans/programmable-service/API_AND_PROTOCOLS.md)|2302|1–2302 in <=400-line reads|
|[.agents/plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)|587|1–400, 401–587|
|[.agents/plans/programmable-service/IMPLEMENTATION_PHASES.md](../plans/programmable-service/IMPLEMENTATION_PHASES.md)|685|1–400, 401–685|
|[.agents/plans/programmable-service/README.md](../plans/programmable-service/README.md)|608|1–400, 401–608|
|[.agents/plans/programmable-service/README_PROPOSAL.md](../plans/programmable-service/README_PROPOSAL.md)|200|1–200|
|[.agents/plans/programmable-service/TODO.md](../plans/programmable-service/TODO.md)|2709|1–2709 in <=400-line reads|

## Live plans — qwen-parity

2 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/qwen-parity/API_ROUTE_FRONTIER.csv](../plans/qwen-parity/API_ROUTE_FRONTIER.csv)|71|1–71|
|[.agents/plans/qwen-parity/CLI_OPTION_FRONTIER.csv](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv)|440|1–400, 401–440|

## Live plans — serving-and-speculation

10 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)|1170|1–400, 401–800, 801–1170|
|[.agents/plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md)|192|1–192|
|[.agents/plans/serving-and-speculation/FUSED_GPU_BATCHING.md](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md)|1065|1–400, 401–800, 801–1065|
|[.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md)|1947|1–1947 in <=400-line reads|
|[.agents/plans/serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md](../plans/serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md)|427|1–400, 401–427|
|[.agents/plans/serving-and-speculation/README.md](../plans/serving-and-speculation/README.md)|241|1–241|
|[.agents/plans/serving-and-speculation/TODO.md](../plans/serving-and-speculation/TODO.md)|3155|1–3155 in <=400-line reads|
|[.agents/plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md](../plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md)|211|1–211|
|[.agents/plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md](../plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md)|135|1–135|
|[.agents/plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md](../plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md)|154|1–154|

## Other retained design and provenance — research

1 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md](../research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md)|10|1–10|

## Live docs — prior art

7 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/docs/prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md](prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md)|98|1–98|
|[.agents/docs/prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md](prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md)|311|1–311|
|[.agents/docs/prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md](prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md)|78|1–78|
|[.agents/docs/prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md](prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md)|147|1–147|
|[.agents/docs/prior-art/RESEARCH_SOURCE_ATLAS.md](prior-art/RESEARCH_SOURCE_ATLAS.md)|125|1–125|
|[.agents/docs/prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md](prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md)|98|1–98|
|[.agents/docs/prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md](prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md)|158|1–158|

## Preserved archive — 2026-q4/docs

8 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md)|228|1–228|
|[.agents/archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md](../archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md)|142|1–142|
|[.agents/archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md)|104|1–104|
|[.agents/archive/2026-q4/docs/original-design-2026-10/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md](../archive/2026-q4/docs/original-design-2026-10/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md)|23979|1–23979 in <=400-line reads|
|[.agents/archive/2026-q4/docs/original-design-2026-10/DESIGN_EVOLUTION_V3_SNAPSHOT.md](../archive/2026-q4/docs/original-design-2026-10/DESIGN_EVOLUTION_V3_SNAPSHOT.md)|892|1–400, 401–800, 801–892|
|[.agents/archive/2026-q4/docs/original-design-2026-10/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md](../archive/2026-q4/docs/original-design-2026-10/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md)|3430|1–3430 in <=400-line reads|
|[.agents/archive/2026-q4/docs/original-design-2026-10/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md](../archive/2026-q4/docs/original-design-2026-10/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md)|474|1–400, 401–474|
|[.agents/archive/2026-q4/docs/original-design-2026-10/README.md](../archive/2026-q4/docs/original-design-2026-10/README.md)|28|1–28|

## Preserved archive — 2026-q4/notes

21 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md)|1712|1–1712 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md)|2986|1–2986 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md)|5478|1–5478 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md)|7808|1–7808 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md)|24157|1–24157 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md)|37454|1–37454 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md)|1346|1–400, 401–800, 801–1200, 1201–1346|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md)|2653|1–2653 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)|7210|1–7210 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)|8081|1–8081 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md)|10454|1–10454 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md)|11100|1–11100 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md)|12295|1–12295 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)|10531|1–10531 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)|14904|1–14904 in <=400-line reads|
|[.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md)|10751|1–10751 in <=400-line reads|
|[.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md)|148|1–148|
|[.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md)|74|1–74|
|[.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md)|59|1–59|
|[.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md)|60|1–60|
|[.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md)|143|1–143|

## Preserved archive — 2026-q4/plans

1 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/archive/2026-q4/plans/populated-hip-serving/TODO.md](../archive/2026-q4/plans/populated-hip-serving/TODO.md)|199|1–199|

## Retained evidence — model-execution/evidence

2 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch](../plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch)|603|1–400, 401–603|
|[.agents/plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch](../plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch)|350|1–350|

## Retained evidence — model-execution/evidence/rocm-extended-prefill-2026-12-11

126 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/README.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/README.md)|305|1–305|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/actual/run.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/actual/run.log.txt)|22|1–22|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/attribution.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/attribution.txt)|79|1–79|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/bench.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/bench.py.txt)|211|1–211|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/bench.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/bench.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/compare-abba.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/compare-abba.py.txt)|64|1–64|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/paging.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/paging.patch.txt)|41|1–41|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile-original.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile-original.patch.txt)|92|1–92|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile-retry.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile-retry.log.txt)|8|1–8|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.log.txt)|12|1–12|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.patch.txt)|92|1–92|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.sh.txt)|85|1–85|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/qualify-paging.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/qualify-paging.sh.txt)|87|1–87|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/record.md)|6|1–6|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/selected-candidate.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/selected-candidate.patch.txt)|272|1–272|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/summarize.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/summarize.py.txt)|35|1–35|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/wire-probe.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/wire-probe.py.txt)|211|1–211|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/wire-probe.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/wire-probe.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/witness.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/witness.patch.txt)|125|1–125|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/build.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/build.sh.txt)|81|1–81|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/compare-recovered.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/compare-recovered.py.txt)|26|1–26|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/record.md)|7|1–7|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/recover.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/recover.py.txt)|208|1–208|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/recover.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/recover.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/response-deadline.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/response-deadline.patch.txt)|870|1–400, 401–800, 801–870|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/build.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/build.sh.txt)|85|1–85|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/cli-final.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/cli-final.sh.txt)|78|1–78|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/compare64.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/compare64.py.txt)|22|1–22|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-final.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-final.patch.txt)|545|1–400, 401–545|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-original.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-original.patch.txt)|523|1–400, 401–523|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-revised.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-revised.patch.txt)|538|1–400, 401–538|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-storage.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-storage.patch.txt)|599|1–400, 401–599|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/edit.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/edit.py.txt)|144|1–144|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/explicit-host.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/explicit-host.patch.txt)|226|1–226|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-envelope.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-envelope.patch.txt)|118|1–118|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-selected.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-selected.patch.txt)|279|1–279|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-storage.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-storage.sh.txt)|87|1–87|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/original-state-test.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/original-state-test.patch.txt)|182|1–182|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/record.md)|10|1–10|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/revised.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/revised.sh.txt)|85|1–85|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run-final.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run-final.py.txt)|217|1–217|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run-final.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run-final.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run.py.txt)|217|1–217|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/state-final.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/state-final.sh.txt)|84|1–84|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/storage-test-full.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/storage-test-full.patch.txt)|236|1–236|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/storage.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/storage.sh.txt)|85|1–85|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/2b-extended-native.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/2b-extended-native.log.txt)|8|1–8|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/2b-extended-vllm.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/2b-extended-vllm.log.txt)|6|1–6|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/build-final.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/build-final.sh.txt)|78|1–78|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/candidate.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/candidate.patch.txt)|343|1–343|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/compare-extended.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/compare-extended.py.txt)|22|1–22|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/decode-screen.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/decode-screen.log.txt)|9|1–9|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/decode-screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/decode-screen.py.txt)|18|1–18|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/explicit-host.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/explicit-host.patch.txt)|277|1–277|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/extended-witness.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/extended-witness.patch.txt)|91|1–91|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/make-witness.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/make-witness.py.txt)|11|1–11|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/matrix.jsonl.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/matrix.jsonl.txt)|4|1–4|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/prepare.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/prepare.py.txt)|108|1–108|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/record.md)|5|1–5|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/run-final.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/run-final.py.txt)|217|1–217|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/run-final.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/run-final.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/selected-candidate.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/selected-candidate.patch.txt)|481|1–400, 401–481|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/witness.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/witness.sh.txt)|89|1–89|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/build.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/build.sh.txt)|80|1–80|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/run.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/run.py.txt)|217|1–217|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/run.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/build.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/build.sh.txt)|81|1–81|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/compare.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/compare.py.txt)|26|1–26|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/output-capacity.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/output-capacity.patch.txt)|320|1–320|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/record.md)|8|1–8|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/recover-27b.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/recover-27b.py.txt)|208|1–208|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/recover-27b.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/recover-27b.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/run.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/run.py.txt)|217|1–217|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/run.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/test-limit.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/test-limit.patch.txt)|11|1–11|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/test-limit.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/test-limit.sh.txt)|81|1–81|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/make-screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/make-screen.py.txt)|34|1–34|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/run.sh.txt)|35|1–35|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/screen.hip.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/screen.hip.txt)|585|1–400, 401–585|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/screen.py.txt)|150|1–150|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/make-screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/make-screen.py.txt)|105|1–105|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/run.sh.txt)|35|1–35|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/screen.hip.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/screen.hip.txt)|537|1–400, 401–537|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/screen.py.txt)|152|1–152|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/make-screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/make-screen.py.txt)|103|1–103|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/run.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/screen.hip.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/screen.hip.txt)|527|1–400, 401–527|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/screen.py.txt)|152|1–152|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/bench.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/bench.py.txt)|145|1–145|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/bench.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/bench.sh.txt)|49|1–49|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/candidate.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/candidate.patch.txt)|68|1–68|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/compare.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/compare.py.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/prepare.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/prepare.py.txt)|85|1–85|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/qualify.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/qualify.sh.txt)|110|1–110|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/record.md)|34|1–34|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/run.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/screen.hip.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/screen.hip.txt)|494|1–400, 401–494|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/screen.py.txt)|150|1–150|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/summarize.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/summarize.py.txt)|29|1–29|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/trace.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/trace.patch.txt)|116|1–116|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/witness.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/witness.patch.txt)|211|1–211|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/make-long-corpus.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/make-long-corpus.sh.txt)|25|1–25|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/normalized-final.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/normalized-final.log.txt)|5|1–5|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-baseline-header.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-baseline-header.md)|95|1–95|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-grid-manifest.json.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-grid-manifest.json.txt)|429|1–400, 401–429|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-medium-27b-manifest.json.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-medium-27b-manifest.json.txt)|206|1–206|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-progress.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-progress.md)|10|1–10|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/pairs.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/pairs.py.txt)|28|1–28|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/record.md)|6|1–6|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/render-numeric-tables.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/render-numeric-tables.py.txt)|61|1–61|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/report-normalized.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/report-normalized.py.txt)|54|1–54|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/report-numeric.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/report-numeric.py.txt)|80|1–80|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume-27b.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume-27b.py.txt)|211|1–211|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume-27b.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume-27b.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume.py.txt)|207|1–207|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-large.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-large.py.txt)|207|1–207|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-large.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-large.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-medium.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-medium.py.txt)|207|1–207|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-medium.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-medium.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run.py.txt)|202|1–202|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/profile-extended.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/profile-extended.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/qk-geometry.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/qk-geometry.py.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/record.md)|36|1–36|

## Retained evidence — model-execution/evidence/rocm-flight-boundary-2026-12-10

110 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md)|316|1–316|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/bench.py.txt)|145|1–145|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/build.sh.txt)|72|1–72|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/candidate.patch.txt)|318|1–318|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail-summary.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail-summary.py.txt)|21|1–21|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail.patch.txt)|265|1–265|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare-profile.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare-profile.py.txt)|96|1–96|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare.py.txt)|177|1–177|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/profile.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify-profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify-profile.sh.txt)|112|1–112|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify.sh.txt)|113|1–113|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/bench.py.txt)|142|1–142|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/binding_gaps.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/binding_gaps.py.txt)|38|1–38|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/build.sh.txt)|79|1–79|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/candidate.patch.txt)|76|1–76|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/compare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/compare.py.txt)|22|1–22|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/native-replay.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/native-replay.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-bench.py.txt)|143|1–143|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-medium.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-medium.py.txt)|147|1–147|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-replay.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-replay.sh.txt)|83|1–83|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/sdk-trace.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/sdk-trace.patch.txt)|78|1–78|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/stages.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/stages.py.txt)|68|1–68|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/summarize.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/summarize.py.txt)|29|1–29|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/witness.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/witness.patch.txt)|211|1–211|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/bench.py.txt)|145|1–145|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/boundary.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/boundary.patch.txt)|154|1–154|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build-boundary.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build-boundary.sh.txt)|78|1–78|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build.sh.txt)|72|1–72|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/candidate.patch.txt)|434|1–400, 401–434|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/prepare.py.txt)|176|1–176|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/profile.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/qualify.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/qualify.sh.txt)|112|1–112|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/bench.py.txt)|147|1–147|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-clean.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-clean.sh.txt)|72|1–72|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-screen.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-screen.sh.txt)|73|1–73|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/candidate.patch.txt)|11|1–11|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/clean-bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/clean-bench.py.txt)|145|1–145|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/trace.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/trace.patch.txt)|51|1–51|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.patch.txt)|211|1–211|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.sh.txt)|91|1–91|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/actor-screen.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/actor-screen.patch.txt)|260|1–260|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build-detail.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build-detail.sh.txt)|72|1–72|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build.sh.txt)|72|1–72|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/detail.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/detail.patch.txt)|315|1–315|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare-detail.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare-detail.py.txt)|149|1–149|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare.py.txt)|138|1–138|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/run.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/run.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/bench.py.txt)|145|1–145|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/build.sh.txt)|72|1–72|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/candidate.patch.txt)|423|1–400, 401–423|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/detail.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/detail.patch.txt)|263|1–263|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/measured.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/measured.patch.txt)|397|1–397|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/prepare.py.txt)|239|1–239|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/profile.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/qualify-profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/qualify-profile.sh.txt)|112|1–112|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/compare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/compare.py.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/replay.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/replay.sh.txt)|109|1–109|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/trace.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/trace.patch.txt)|116|1–116|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench-refined.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench-refined.py.txt)|150|1–150|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench.py.txt)|150|1–150|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build-refined.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build-refined.sh.txt)|73|1–73|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build.sh.txt)|72|1–72|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/candidate.patch.txt)|30|1–30|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined-witness.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined-witness.patch.txt)|239|1–239|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined.patch.txt)|41|1–41|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails-projection.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails-projection.patch.txt)|11|1–11|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.py.txt)|87|1–87|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.sh.txt)|45|1–45|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness-refined.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness-refined.sh.txt)|86|1–86|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.patch.txt)|228|1–228|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.sh.txt)|86|1–86|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/build-profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/build-profile.sh.txt)|72|1–72|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/gaps.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/gaps.py.txt)|48|1–48|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/pairs.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/pairs.py.txt)|28|1–28|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-native.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-native.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-vllm.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-vllm.sh.txt)|19|1–19|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay-more.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay-more.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay.sh.txt)|16|1–16|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/retokenize.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/retokenize.py.txt)|10|1–10|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run-more.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run-more.py.txt)|196|1–196|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run.py.txt)|196|1–196|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace-summary.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace-summary.py.txt)|81|1–81|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace.patch.txt)|87|1–87|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/vllm-trace.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/vllm-trace.py.txt)|45|1–45|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/bench.py.txt)|145|1–145|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary-summary.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary-summary.py.txt)|24|1–24|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary.patch.txt)|154|1–154|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-boundary.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-boundary.sh.txt)|77|1–77|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-clean.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-clean.sh.txt)|72|1–72|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-screen.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-screen.sh.txt)|77|1–77|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/candidate.patch.txt)|109|1–109|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/fence.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/fence.patch.txt)|279|1–279|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/gap-bands.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/gap-bands.py.txt)|26|1–26|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/long-gaps.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/long-gaps.py.txt)|25|1–25|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare-fences.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare-fences.py.txt)|105|1–105|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare.py.txt)|130|1–130|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/profile.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/run.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/run.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/screen.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/screen.patch.txt)|112|1–112|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/witness.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/witness.sh.txt)|91|1–91|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/alloc.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/alloc.patch.txt)|27|1–27|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/bench.py.txt)|145|1–145|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/build.sh.txt)|72|1–72|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/candidate.patch.txt)|210|1–210|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/detail.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/detail.patch.txt)|277|1–277|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/prepare.py.txt)|136|1–136|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/probe.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/probe.sh.txt)|83|1–83|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile-candidate.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile-candidate.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile.sh.txt)|37|1–37|
|[.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/qualify-profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/qualify-profile.sh.txt)|120|1–120|

## Retained evidence — model-execution/evidence/rocm-long-attention-2026-12-10

12 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)|31|1–31|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench-r2.py.txt](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench-r2.py.txt)|138|1–138|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench.py.txt](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench.py.txt)|138|1–138|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/broad-paged-prefill.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/broad-paged-prefill.patch)|636|1–400, 401–636|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/coalesced-serial-tables.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/coalesced-serial-tables.patch)|109|1–109|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/fixed-shape-c8-long-witness.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/fixed-shape-c8-long-witness.patch)|211|1–211|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r2.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r2.patch)|564|1–400, 401–564|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r4.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r4.patch)|571|1–400, 401–571|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/interrupted-pv.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/interrupted-pv.patch)|292|1–292|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/qk-page-writer.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/qk-page-writer.patch)|76|1–76|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay-r2.sh.txt](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay-r2.sh.txt)|83|1–83|
|[.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay.sh.txt](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay.sh.txt)|85|1–85|

## Public engineering, workload and user-owned visual records

17 snapshot records.

|Record|Snapshot lines|Read range / note|
|---|---:|---|
|[README.md](../../README.md)|361|1–361; user-owned, read only|
|[docs/CLI.md](../../docs/CLI.md)|743|1–400, 401–743|
|[docs/DEVELOPMENT.md](../../docs/DEVELOPMENT.md)|437|1–400, 401–437|
|[docs/ENGINEERING_SPECIFICATION.md](../../docs/ENGINEERING_SPECIFICATION.md)|954|1–400, 401–800, 801–954|
|[docs/OPENAI.md](../../docs/OPENAI.md)|400|1–400|
|[docs/PUBLICATION_AND_REVIEW_CHECKLIST.md](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md)|89|1–89|
|[docs/README.md](../../docs/README.md)|117|1–117|
|[docs/REFERENCES.md](../../docs/REFERENCES.md)|95|1–95|
|[docs/WHITEPAPER.md](../../docs/WHITEPAPER.md)|443|1–400, 401–443|
|[docs/architecture-overview.svg](../../docs/architecture-overview.svg)|—|User/public visual record; preserve, inspect as relevant|
|[docs/model-benchmarks.svg](../../docs/model-benchmarks.svg)|—|User/public visual record; preserve, inspect as relevant|
|[docs/screenshots/README.md](../../docs/screenshots/README.md)|21|1–21|
|[docs/screenshots/cli.png](../../docs/screenshots/cli.png)|—|User/public visual record; preserve, inspect as relevant|
|[docs/screenshots/web.png](../../docs/screenshots/web.png)|—|User/public visual record; preserve, inspect as relevant|
|[tools/serve-workloads/README.md](../../tools/serve-workloads/README.md)|316|1–316|
|[tools/serve-workloads/engineering-long.md](../../tools/serve-workloads/engineering-long.md)|2730|1–2730 in <=400-line reads|
|[tools/serve-workloads/engineering.md](../../tools/serve-workloads/engineering.md)|1402|1–400, 401–800, 801–1200, 1201–1402|

**Snapshot coverage:** 496 agent records, 18 root/public/workload records (510 text records total and 4 visual assets). All 487 previous agent paths survive. Four new handoff documents above are additional. No inventory count substitutes for actual content review.
