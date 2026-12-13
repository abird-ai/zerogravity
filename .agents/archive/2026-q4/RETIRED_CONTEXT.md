# Retired context — historical Git records

Consolidated 13 December 2026. This is an archive locator, not another handoff,
plan or reading requirement. The sole live entrances are
[current handoff](../../docs/CURRENT_HANDOFF.md),
[implementation plan](../../plans/FULL_IMPLEMENTATION_PLAN.md),
and [plan queue](../../plans/TODO.md). Technical specifications, original
[decision register](../../docs/ORIGINAL_DECISION_REGISTER_2026-10-17.md),
owning checklists and measured evidence remain in the live tree.

The exact pre-consolidation source is the reachable signed commit:

```sh
base=e7c448e5ac5e0ce4efcbb284335414f5bbb411c7
git show "$base:.agents/docs/CURRENT_HANDOFF.md"
# For any path listed below: git show "$base:<original-path>"
```

All retired, moved and replaced text is recoverable byte-for-byte at that
commit. Old relative links are interpreted against the original Git tree
(`git ls-tree -r --name-only "$base"`). Do not restore or execute old
handoff instructions merely because a historical section says open/held/next.
Unique actual requirements and measured scopes remain with their live owners;
the old full prose and precise chronology are preserved in Git, not duplicated.

Previously documented gaps in the rewritten original 33-node history,
129/191-source aggregates, complete removed 70-report set and exact H15
title/evidence are unchanged. This consolidation does not recover missing
historical objects or modify history. Retain the older surviving embedded
94-source/13-appendix/three-snapshot record at its exact path below.

## Replaced live entrances

- `.agents/docs/CURRENT_HANDOFF.md` — prior complete version at the pinned commit above.
- `.agents/plans/FULL_IMPLEMENTATION_PLAN.md` — prior complete version at the pinned commit above.
- `.agents/plans/TODO.md` — prior complete version at the pinned commit above.
- `.agents/docs/CURRENT_BASELINE.md` — prior complete version at the pinned commit above.

The detailed benchmark sections of the old baseline now live in
[measured execution history](../../plans/model-execution/evidence/PERFORMANCE_HISTORY.md).
Current measurements and owner evidence are indexed by
[current baseline](../../docs/CURRENT_BASELINE.md).

## Accepted baseline and original status

- <a id="retired-agents-plans-current-status-and-tracking-md"></a> `.agents/plans/CURRENT_STATUS_AND_TRACKING.md`

Earlier original acceptance and contribution records, also reachable in Git:

- Original accepted-baseline TODO: `git show 1a22597d9fda50ad71c43ae08f8660fb5b014218:.agents/plans/accepted-baseline/TODO.md`
- Original decision register: `git show 1a22597d9fda50ad71c43ae08f8660fb5b014218:.agents/plans/DECISION_REGISTER.md`

<a id="original-contribution-policy"></a>
- Original MIT/AI disclosure/contribution decision: `git show 1a22597d9fda50ad71c43ae08f8660fb5b014218:.agents/plans/OPEN_CONTRIBUTION_AI_DEVELOPMENT_AND_MIT_POLICY_2026-10-15.md`

## Superseded master and migration plans

- <a id="retired-agents-plans-implementation-roadmap-md"></a> `.agents/plans/IMPLEMENTATION_ROADMAP.md`
- <a id="retired-agents-plans-zerogravity-master-plan-2026-10-10-md"></a> `.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md`
- <a id="retired-agents-plans-fabric-vnext-handoff-md"></a> `.agents/plans/fabric-vnext/HANDOFF.md`
- <a id="retired-agents-plans-fabric-vnext-todo-md"></a> `.agents/plans/fabric-vnext/TODO.md`
- <a id="retired-agents-plans-fabric-vnext-transition-handoff-md"></a> `.agents/plans/fabric-vnext-transition/HANDOFF.md`

## Original architecture and recovered October design

- <a id="retired-agents-archive-2026-q4-docs-architecture-reconciliation-and-authority-md"></a> `.agents/archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md`
- <a id="retired-agents-archive-2026-q4-docs-architecture-v4-critical-review-2026-10-12-md"></a> `.agents/archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md`
- <a id="retired-agents-archive-2026-q4-docs-final-architecture-review-2026-10-12-md"></a> `.agents/archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md`
- <a id="retired-agents-archive-2026-q4-docs-original-design-2026-10-comprehensive-multimodal-design-handoff-2026-10-15-md"></a> `.agents/archive/2026-q4/docs/original-design-2026-10/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md`
- <a id="retired-agents-archive-2026-q4-docs-original-design-2026-10-design-evolution-v3-snapshot-md"></a> `.agents/archive/2026-q4/docs/original-design-2026-10/DESIGN_EVOLUTION_V3_SNAPSHOT.md`
- <a id="retired-agents-archive-2026-q4-docs-original-design-2026-10-full-comprehensive-agent-handoff-2026-10-17-md"></a> `.agents/archive/2026-q4/docs/original-design-2026-10/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md`
- <a id="retired-agents-archive-2026-q4-docs-original-design-2026-10-prior-art-historical-master-handoff-v2-md"></a> `.agents/archive/2026-q4/docs/original-design-2026-10/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md`
- <a id="retired-agents-archive-2026-q4-docs-original-design-2026-10-readme-md"></a> `.agents/archive/2026-q4/docs/original-design-2026-10/README.md`

## Historical interval concordances

- <a id="retired-agents-docs-desktop-portability-history-and-open-work-2026-12-03-md"></a> `.agents/docs/DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md`
- <a id="retired-agents-docs-programmable-stack-history-and-open-work-2026-11-30-md"></a> `.agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md`
- <a id="retired-agents-docs-rocm-cold-load-history-and-open-work-2026-12-08-md"></a> `.agents/docs/ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md`
- <a id="retired-agents-docs-rocm-direct-paged-history-and-open-work-2026-12-10-md"></a> `.agents/docs/ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md`
- <a id="retired-agents-docs-rocm-extended-and-prefill-history-and-open-work-2026-12-11-md"></a> `.agents/docs/ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md`
- <a id="retired-agents-docs-rocm-flight-boundary-history-and-open-work-2026-12-10-md"></a> `.agents/docs/ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md`
- <a id="retired-agents-docs-rocm-kv-storage-history-and-open-work-2026-12-09-md"></a> `.agents/docs/ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md`
- <a id="retired-agents-docs-rocm-performance-history-and-open-work-2026-12-08-md"></a> `.agents/docs/ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md`
- <a id="retired-agents-docs-rocm-prefill-history-and-open-work-2026-12-09-md"></a> `.agents/docs/ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md`
- <a id="retired-agents-docs-rocm-prefix-retention-history-and-open-work-2026-12-12-md"></a> `.agents/docs/ROCM_PREFIX_RETENTION_HISTORY_AND_OPEN_WORK_2026-12-12.md`
- <a id="retired-agents-docs-rocm-prefix-reuse-history-and-open-work-2026-12-11-md"></a> `.agents/docs/ROCM_PREFIX_REUSE_HISTORY_AND_OPEN_WORK_2026-12-11.md`
- <a id="retired-agents-docs-rocm-weight-projection-history-and-open-work-2026-12-07-md"></a> `.agents/docs/ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md`
- <a id="retired-agents-docs-rocm-workspace-history-and-open-work-2026-12-08-md"></a> `.agents/docs/ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md`

## Dated handoffs and starting prompts

- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-14-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-15-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-18-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-20-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-21-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-22-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-23-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-24-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-24-foundations-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-25-foundations-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-25-phase1-exit-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-26-ux9b-exit-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-26-ux-pm1-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-27-oa4b-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-27-oa7d-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md`
- <a id="retired-agents-archive-2026-q4-notes-full-comprehensive-handoff-2026-11-28-ux11d-recovery-md"></a> `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md`
- <a id="retired-agents-archive-2026-q4-notes-next-agent-2026-11-26-ux9c-md"></a> `.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md`
- <a id="retired-agents-archive-2026-q4-notes-next-agent-2026-11-26-ux-p4b-md"></a> `.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md`
- <a id="retired-agents-archive-2026-q4-notes-next-agent-2026-11-27-oa4c-md"></a> `.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md`
- <a id="retired-agents-archive-2026-q4-notes-next-agent-2026-11-27-oa7e-md"></a> `.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md`
- <a id="retired-agents-archive-2026-q4-notes-next-agent-2026-11-28-ux11d-md"></a> `.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-11-29-programmable-stack-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-11-30-native-transfers-recovery-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-03-desktop-portability-and-release-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-06-cached-decode-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-07-staggered-kv-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-08-prefill-and-submission-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-08-provider-workspace-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-08-resident-upload-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-09-admitted-prefill-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-09-kv-storage-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-09-packed-attention-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-10-direct-paged-long-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-10-flight-boundary-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-11-extended-and-prefill-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-11_EXTENDED_AND_PREFILL.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-11-prefix-reuse-and-retention-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-11_PREFIX_REUSE_AND_RETENTION.md`
- <a id="retired-agents-docs-full-comprehensive-handoff-2026-12-12-historical-prefix-reuse-md"></a> `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-12_HISTORICAL_PREFIX_REUSE.md`
- <a id="retired-agents-docs-next-agent-2026-11-29-programmable-stack-md"></a> `.agents/docs/NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md`
- <a id="retired-agents-docs-next-agent-2026-11-30-native-continuation-md"></a> `.agents/docs/NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md`
- <a id="retired-agents-docs-next-agent-2026-12-03-desktop-portability-md"></a> `.agents/docs/NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md`
- <a id="retired-agents-docs-next-agent-2026-12-06-cached-decode-md"></a> `.agents/docs/NEXT_AGENT_2026-12-06_CACHED_DECODE.md`
- <a id="retired-agents-docs-next-agent-2026-12-07-staggered-kv-md"></a> `.agents/docs/NEXT_AGENT_2026-12-07_STAGGERED_KV.md`
- <a id="retired-agents-docs-next-agent-2026-12-08-prefill-and-submission-md"></a> `.agents/docs/NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md`
- <a id="retired-agents-docs-next-agent-2026-12-08-provider-workspace-md"></a> `.agents/docs/NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md`
- <a id="retired-agents-docs-next-agent-2026-12-08-resident-upload-md"></a> `.agents/docs/NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md`
- <a id="retired-agents-docs-next-agent-2026-12-09-admitted-prefill-md"></a> `.agents/docs/NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md`
- <a id="retired-agents-docs-next-agent-2026-12-09-kv-storage-md"></a> `.agents/docs/NEXT_AGENT_2026-12-09_KV_STORAGE.md`
- <a id="retired-agents-docs-next-agent-2026-12-09-packed-attention-md"></a> `.agents/docs/NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md`
- <a id="retired-agents-docs-next-agent-2026-12-10-direct-paged-long-md"></a> `.agents/docs/NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md`
- <a id="retired-agents-docs-next-agent-2026-12-10-flight-boundary-md"></a> `.agents/docs/NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md`
- <a id="retired-agents-docs-next-agent-2026-12-11-extended-and-prefill-md"></a> `.agents/docs/NEXT_AGENT_2026-12-11_EXTENDED_AND_PREFILL.md`
- <a id="retired-agents-docs-next-agent-2026-12-11-prefix-reuse-and-retention-md"></a> `.agents/docs/NEXT_AGENT_2026-12-11_PREFIX_REUSE_AND_RETENTION.md`
- <a id="retired-agents-docs-next-agent-2026-12-12-historical-prefix-reuse-md"></a> `.agents/docs/NEXT_AGENT_2026-12-12_HISTORICAL_PREFIX_REUSE.md`

## Retired reading inventories and navigation

- <a id="retired-agents-docs-plan-continuation-2026-12-11-md"></a> `.agents/docs/PLAN-CONTINUATION-2026-12-11.md`
- <a id="retired-agents-docs-reading-map-2026-12-11-prefix-reuse-and-retention-md"></a> `.agents/docs/READING_MAP_2026-12-11_PREFIX_REUSE_AND_RETENTION.md`
- <a id="retired-agents-docs-reading-map-2026-12-12-historical-prefix-reuse-md"></a> `.agents/docs/READING_MAP_2026-12-12_HISTORICAL_PREFIX_REUSE.md`

## Relocated technical records

These records remain readable in the owning plan; the old path is also
recoverable at the same pinned Git commit. Measurements, source scope
and negative decisions are retained, not repeated in the handoff.

- `.agents/docs/HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md` → [HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md](../../plans/model-execution/evidence/HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md)
- `.agents/docs/PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md` → [PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md](../../plans/model-execution/evidence/PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)
- `.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md` → [PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md](../../plans/model-execution/evidence/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
- `.agents/docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md` → [REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md](../../plans/model-execution/evidence/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
- `.agents/docs/ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md` → [ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md](../../plans/model-execution/evidence/ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md)
- `.agents/docs/ROCM_BRANCH_FRONTIER_REUSE_2026-12-12.md` → [ROCM_BRANCH_FRONTIER_REUSE_2026-12-12.md](../../plans/serving-and-speculation/evidence/ROCM_BRANCH_FRONTIER_REUSE_2026-12-12.md)
- `.agents/docs/ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md` → [ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md](../../plans/model-execution/evidence/ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md)
- `.agents/docs/ROCM_COLD_PREFIX_PRODUCTION_2026-12-12.md` → [ROCM_COLD_PREFIX_PRODUCTION_2026-12-12.md](../../plans/serving-and-speculation/evidence/ROCM_COLD_PREFIX_PRODUCTION_2026-12-12.md)
- `.agents/docs/ROCM_CONSERVATIVE_TIER_SELECTOR_2026-12-13.md` → [ROCM_CONSERVATIVE_TIER_SELECTOR_2026-12-13.md](../../plans/memory-and-streaming/evidence/ROCM_CONSERVATIVE_TIER_SELECTOR_2026-12-13.md)
- `.agents/docs/ROCM_DECODE_PREFILL_COMPATIBILITY_2026-12-12.md` → [ROCM_DECODE_PREFILL_COMPATIBILITY_2026-12-12.md](../../plans/serving-and-speculation/evidence/ROCM_DECODE_PREFILL_COMPATIBILITY_2026-12-12.md)
- `.agents/docs/ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md` → [ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md](../../plans/model-execution/evidence/ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md)
- `.agents/docs/ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md` → [ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md](../../plans/serving-and-speculation/evidence/ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md)
- `.agents/docs/ROCM_IDLE_RAM_PREFIX_PLACEMENT_2026-12-12.md` → [ROCM_IDLE_RAM_PREFIX_PLACEMENT_2026-12-12.md](../../plans/memory-and-streaming/evidence/ROCM_IDLE_RAM_PREFIX_PLACEMENT_2026-12-12.md)
- `.agents/docs/ROCM_IDLE_SSD_PREFIX_PLACEMENT_2026-12-13.md` → [ROCM_IDLE_SSD_PREFIX_PLACEMENT_2026-12-13.md](../../plans/memory-and-streaming/evidence/ROCM_IDLE_SSD_PREFIX_PLACEMENT_2026-12-13.md)
- `.agents/docs/ROCM_LIVE_RAM_PROMOTION_ECONOMICS_2026-12-13.md` → [ROCM_LIVE_RAM_PROMOTION_ECONOMICS_2026-12-13.md](../../plans/memory-and-streaming/evidence/ROCM_LIVE_RAM_PROMOTION_ECONOMICS_2026-12-13.md)
- `.agents/docs/ROCM_LOCAL_SSD_IMAGE_2026-12-13.md` → [ROCM_LOCAL_SSD_IMAGE_2026-12-13.md](../../plans/memory-and-streaming/evidence/ROCM_LOCAL_SSD_IMAGE_2026-12-13.md)
- `.agents/docs/ROCM_NATIVE_HOST_IMAGE_2026-12-12.md` → [ROCM_NATIVE_HOST_IMAGE_2026-12-12.md](../../plans/memory-and-streaming/evidence/ROCM_NATIVE_HOST_IMAGE_2026-12-12.md)
- `.agents/docs/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md` → [ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md](../../plans/model-execution/evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md)
- `.agents/docs/ROCM_PARITY_ARCHITECTURE_2026-12-09.md` → [ROCM_PARITY_ARCHITECTURE_2026-12-09.md](../../plans/cpu-gpu-optimization/ROCM_PARITY_ARCHITECTURE_2026-12-09.md)
- `.agents/docs/ROCM_PARTIAL_HIT_ADAPTATION_2026-12-12.md` → [ROCM_PARTIAL_HIT_ADAPTATION_2026-12-12.md](../../plans/serving-and-speculation/evidence/ROCM_PARTIAL_HIT_ADAPTATION_2026-12-12.md)
- `.agents/docs/ROCM_PRACTICAL_PREFIX_RETENTION_BASELINE_2026-12-12.md` → [ROCM_PRACTICAL_PREFIX_RETENTION_BASELINE_2026-12-12.md](../../plans/serving-and-speculation/evidence/ROCM_PRACTICAL_PREFIX_RETENTION_BASELINE_2026-12-12.md)
- `.agents/docs/ROCM_PREFIX_SHAPE_ATTRIBUTION_2026-12-12.md` → [ROCM_PREFIX_SHAPE_ATTRIBUTION_2026-12-12.md](../../plans/serving-and-speculation/evidence/ROCM_PREFIX_SHAPE_ATTRIBUTION_2026-12-12.md)
- `.agents/docs/ROCM_PREFIX_STAGE3_QUALIFICATION_2026-12-12.md` → [ROCM_PREFIX_STAGE3_QUALIFICATION_2026-12-12.md](../../plans/serving-and-speculation/evidence/ROCM_PREFIX_STAGE3_QUALIFICATION_2026-12-12.md)
- `.agents/docs/ROCM_RAM_PLACEMENT_GUARDS_AND_TRIM_2026-12-13.md` → [ROCM_RAM_PLACEMENT_GUARDS_AND_TRIM_2026-12-13.md](../../plans/memory-and-streaming/evidence/ROCM_RAM_PLACEMENT_GUARDS_AND_TRIM_2026-12-13.md)
- `.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md` → [ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md](../../plans/model-execution/evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md)
- `.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md` → [ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md](../../plans/model-execution/evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md)
- `.agents/docs/ROCM_SELECTED_RAM_PROMOTION_2026-12-13.md` → [ROCM_SELECTED_RAM_PROMOTION_2026-12-13.md](../../plans/memory-and-streaming/evidence/ROCM_SELECTED_RAM_PROMOTION_2026-12-13.md)
- `.agents/docs/ROCM_THREE_TIER_POLICY_2026-12-13.md` → [ROCM_THREE_TIER_POLICY_2026-12-13.md](../../plans/memory-and-streaming/evidence/ROCM_THREE_TIER_POLICY_2026-12-13.md)
- `.agents/docs/ROCM_TIER_FRONTIER_COSTS_2026-12-13.md` → [ROCM_TIER_FRONTIER_COSTS_2026-12-13.md](../../plans/memory-and-streaming/evidence/ROCM_TIER_FRONTIER_COSTS_2026-12-13.md)

## Closed plan records

- [Populated HIP serving](plans/populated-hip-serving/TODO.md): original qualified scope.
- [Fabric transition](../../plans/fabric-vnext-transition/TODO.md): accepted bounded migration, delegated later requirements.


The retained frozen benchmark excerpts under `tools/serve-workloads/` and
run-local evidence snapshots retain their original content, including old
relative paths. They are inputs/evidence, not current documentation navigation.
Vendored upstream documentation is likewise outside this consolidation.
