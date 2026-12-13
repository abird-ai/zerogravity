# 11 Dec ROCm capacity, workload and prefill source archive

These are **inert historical source recipes and compact retained records**, copied from the completed run-local directories at the user's request. Exact bytes, with identical copies stored once. Do not execute old scripts directly or automatically apply their overlays. They depend on particular base commits, Nix closures, approved source/cache, host/device ownership and current authorization. Selected runtime is in Git; old failures and rejected screen variants are retained as context.

Historical context: [11 Dec master](../../../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-docs-full-comprehensive-handoff-2026-12-11-extended-and-prefill-md), [history companion](../../../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-docs-rocm-extended-and-prefill-history-and-open-work-2026-12-11-md), [attribution](../ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md) and [harness recovery](../HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md). Earlier original documents remain recoverable from Git; follow the [current handoff](../../../../docs/CURRENT_HANDOFF.md) for live work.

No weights, binaries, complete build logs, private credentials or large raw profiler CSVs are included. The completed 0.8B trace receipt/log and aggregate attribution, the sustained-output matrix and two compact lifecycle summary logs are retained because the conversation was interrupted after they completed. The full traces, original prompts and raw serving JSON remain at their original L5/X2 paths; see the actual evidence map. Local benchmark fixture keys are not deployment credentials. The later paging candidate recipes and compact record were added after the original archive snapshot; the actual runtime was accepted at b3b6e196. Revalidate ownership and source before using any historical recipe. This archive is not a new evidence-pinning or test-discovery workflow.

## Recipe map


### zg-08-prefill-attribution-20261211

- `tmp/zg-08-prefill-attribution-20261211/actual/run.log` → [zg-08-prefill-attribution-20261211/actual/run.log.txt](zg-08-prefill-attribution-20261211/actual/run.log.txt)

- `tmp/zg-08-prefill-attribution-20261211/attribution.txt` → [zg-08-prefill-attribution-20261211/attribution.txt](zg-08-prefill-attribution-20261211/attribution.txt)

- `tmp/zg-08-prefill-attribution-20261211/profile-original.patch` → [zg-08-prefill-attribution-20261211/profile-original.patch.txt](zg-08-prefill-attribution-20261211/profile-original.patch.txt)

- `tmp/zg-08-prefill-attribution-20261211/profile-retry.log` → [zg-08-prefill-attribution-20261211/profile-retry.log.txt](zg-08-prefill-attribution-20261211/profile-retry.log.txt)

- `tmp/zg-08-prefill-attribution-20261211/profile.log` → [zg-08-prefill-attribution-20261211/profile.log.txt](zg-08-prefill-attribution-20261211/profile.log.txt)

- `tmp/zg-08-prefill-attribution-20261211/profile.patch` → [zg-08-prefill-attribution-20261211/profile.patch.txt](zg-08-prefill-attribution-20261211/profile.patch.txt)

- `tmp/zg-08-prefill-attribution-20261211/profile.sh` → [zg-08-prefill-attribution-20261211/profile.sh.txt](zg-08-prefill-attribution-20261211/profile.sh.txt)

- `tmp/zg-08-prefill-attribution-20261211/summarize.py` → [zg-08-prefill-attribution-20261211/summarize.py.txt](zg-08-prefill-attribution-20261211/summarize.py.txt)


### zg-all-model-parity-20261211

- `tmp/zg-all-model-parity-20261211/build.sh` → [zg-all-model-parity-20261211/build.sh.txt](zg-all-model-parity-20261211/build.sh.txt)

- `tmp/zg-all-model-parity-20261211/compare-recovered.py` → [zg-all-model-parity-20261211/compare-recovered.py.txt](zg-all-model-parity-20261211/compare-recovered.py.txt)

- `tmp/zg-all-model-parity-20261211/record.md` → [zg-all-model-parity-20261211/record.md](zg-all-model-parity-20261211/record.md)

- `tmp/zg-all-model-parity-20261211/recover.py` → [zg-all-model-parity-20261211/recover.py.txt](zg-all-model-parity-20261211/recover.py.txt)

- `tmp/zg-all-model-parity-20261211/recover.sh` → [zg-all-model-parity-20261211/recover.sh.txt](zg-all-model-parity-20261211/recover.sh.txt)

- `tmp/zg-all-model-parity-20261211/response-deadline.patch` → [zg-all-model-parity-20261211/response-deadline.patch.txt](zg-all-model-parity-20261211/response-deadline.patch.txt)


### zg-context64-20261211

- `tmp/zg-context64-20261211/build.sh` → [zg-context64-20261211/build.sh.txt](zg-context64-20261211/build.sh.txt)

- `tmp/zg-context64-20261211/cli-final.sh` → [zg-context64-20261211/cli-final.sh.txt](zg-context64-20261211/cli-final.sh.txt)

- `tmp/zg-context64-20261211/compare64.py` → [zg-context64-20261211/compare64.py.txt](zg-context64-20261211/compare64.py.txt)

- `tmp/zg-context64-20261211/context64-final.patch` → [zg-context64-20261211/context64-final.patch.txt](zg-context64-20261211/context64-final.patch.txt)

- `tmp/zg-context64-20261211/context64-original.patch` → [zg-context64-20261211/context64-original.patch.txt](zg-context64-20261211/context64-original.patch.txt)

- `tmp/zg-context64-20261211/context64-revised.patch` → [zg-context64-20261211/context64-revised.patch.txt](zg-context64-20261211/context64-revised.patch.txt)

- `tmp/zg-context64-20261211/context64-storage.patch` → [zg-context64-20261211/context64-storage.patch.txt](zg-context64-20261211/context64-storage.patch.txt)

- `tmp/zg-context64-20261211/context64.patch` → [zg-context64-20261211/context64-original.patch.txt](zg-context64-20261211/context64-original.patch.txt)

- `tmp/zg-context64-20261211/edit.py` → [zg-context64-20261211/edit.py.txt](zg-context64-20261211/edit.py.txt)

- `tmp/zg-context64-20261211/explicit-host.patch` → [zg-context64-20261211/explicit-host.patch.txt](zg-context64-20261211/explicit-host.patch.txt)

- `tmp/zg-context64-20261211/host-envelope.patch` → [zg-context64-20261211/host-envelope.patch.txt](zg-context64-20261211/host-envelope.patch.txt)

- `tmp/zg-context64-20261211/host-selected.patch` → [zg-context64-20261211/host-selected.patch.txt](zg-context64-20261211/host-selected.patch.txt)

- `tmp/zg-context64-20261211/host-storage.sh` → [zg-context64-20261211/host-storage.sh.txt](zg-context64-20261211/host-storage.sh.txt)

- `tmp/zg-context64-20261211/original-state-test.patch` → [zg-context64-20261211/original-state-test.patch.txt](zg-context64-20261211/original-state-test.patch.txt)

- `tmp/zg-context64-20261211/record.md` → [zg-context64-20261211/record.md](zg-context64-20261211/record.md)

- `tmp/zg-context64-20261211/revised.sh` → [zg-context64-20261211/revised.sh.txt](zg-context64-20261211/revised.sh.txt)

- `tmp/zg-context64-20261211/run-final.py` → [zg-context64-20261211/run-final.py.txt](zg-context64-20261211/run-final.py.txt)

- `tmp/zg-context64-20261211/run-final.sh` → [zg-context64-20261211/run-final.sh.txt](zg-context64-20261211/run-final.sh.txt)

- `tmp/zg-context64-20261211/run.py` → [zg-context64-20261211/run.py.txt](zg-context64-20261211/run.py.txt)

- `tmp/zg-context64-20261211/run.sh` → [zg-context64-20261211/run.sh.txt](zg-context64-20261211/run.sh.txt)

- `tmp/zg-context64-20261211/state-final.sh` → [zg-context64-20261211/state-final.sh.txt](zg-context64-20261211/state-final.sh.txt)

- `tmp/zg-context64-20261211/storage-test-full.patch` → [zg-context64-20261211/storage-test-full.patch.txt](zg-context64-20261211/storage-test-full.patch.txt)

- `tmp/zg-context64-20261211/storage.sh` → [zg-context64-20261211/storage.sh.txt](zg-context64-20261211/storage.sh.txt)


### zg-extended-output-20261211

- `tmp/zg-extended-output-20261211/2b-extended-native.log` → [zg-extended-output-20261211/2b-extended-native.log.txt](zg-extended-output-20261211/2b-extended-native.log.txt)

- `tmp/zg-extended-output-20261211/2b-extended-vllm.log` → [zg-extended-output-20261211/2b-extended-vllm.log.txt](zg-extended-output-20261211/2b-extended-vllm.log.txt)

- `tmp/zg-extended-output-20261211/build-final.sh` → [zg-extended-output-20261211/build-final.sh.txt](zg-extended-output-20261211/build-final.sh.txt)

- `tmp/zg-extended-output-20261211/candidate.patch` → [zg-extended-output-20261211/candidate.patch.txt](zg-extended-output-20261211/candidate.patch.txt)

- `tmp/zg-extended-output-20261211/compare-extended.py` → [zg-extended-output-20261211/compare-extended.py.txt](zg-extended-output-20261211/compare-extended.py.txt)

- `tmp/zg-extended-output-20261211/decode-screen.log` → [zg-extended-output-20261211/decode-screen.log.txt](zg-extended-output-20261211/decode-screen.log.txt)

- `tmp/zg-extended-output-20261211/decode-screen.py` → [zg-extended-output-20261211/decode-screen.py.txt](zg-extended-output-20261211/decode-screen.py.txt)

- `tmp/zg-extended-output-20261211/explicit-host.patch` → [zg-extended-output-20261211/explicit-host.patch.txt](zg-extended-output-20261211/explicit-host.patch.txt)

- `tmp/zg-extended-output-20261211/extended-witness.patch` → [zg-extended-output-20261211/extended-witness.patch.txt](zg-extended-output-20261211/extended-witness.patch.txt)

- `tmp/zg-extended-output-20261211/make-witness.py` → [zg-extended-output-20261211/make-witness.py.txt](zg-extended-output-20261211/make-witness.py.txt)

- `tmp/zg-extended-output-20261211/matrix.jsonl` → [zg-extended-output-20261211/matrix.jsonl.txt](zg-extended-output-20261211/matrix.jsonl.txt)

- `tmp/zg-extended-output-20261211/prepare.py` → [zg-extended-output-20261211/prepare.py.txt](zg-extended-output-20261211/prepare.py.txt)

- `tmp/zg-extended-output-20261211/record.md` → [zg-extended-output-20261211/record.md](zg-extended-output-20261211/record.md)

- `tmp/zg-extended-output-20261211/run-final.py` → [zg-extended-output-20261211/run-final.py.txt](zg-extended-output-20261211/run-final.py.txt)

- `tmp/zg-extended-output-20261211/run-final.sh` → [zg-extended-output-20261211/run-final.sh.txt](zg-extended-output-20261211/run-final.sh.txt)

- `tmp/zg-extended-output-20261211/selected-candidate.patch` → [zg-extended-output-20261211/selected-candidate.patch.txt](zg-extended-output-20261211/selected-candidate.patch.txt)

- `tmp/zg-extended-output-20261211/witness.sh` → [zg-extended-output-20261211/witness.sh.txt](zg-extended-output-20261211/witness.sh.txt)


### zg-host-config-20261211

- `tmp/zg-host-config-20261211/build.sh` → [zg-host-config-20261211/build.sh.txt](zg-host-config-20261211/build.sh.txt)

- `tmp/zg-host-config-20261211/explicit-host-final.patch` → [zg-extended-output-20261211/explicit-host.patch.txt](zg-extended-output-20261211/explicit-host.patch.txt)

- `tmp/zg-host-config-20261211/explicit-host.patch` → [zg-context64-20261211/explicit-host.patch.txt](zg-context64-20261211/explicit-host.patch.txt)

- `tmp/zg-host-config-20261211/host-selected.patch` → [zg-context64-20261211/host-selected.patch.txt](zg-context64-20261211/host-selected.patch.txt)

- `tmp/zg-host-config-20261211/run.py` → [zg-host-config-20261211/run.py.txt](zg-host-config-20261211/run.py.txt)

- `tmp/zg-host-config-20261211/run.sh` → [zg-host-config-20261211/run.sh.txt](zg-host-config-20261211/run.sh.txt)


### zg-output-capacity-20261211

- `tmp/zg-output-capacity-20261211/build.sh` → [zg-output-capacity-20261211/build.sh.txt](zg-output-capacity-20261211/build.sh.txt)

- `tmp/zg-output-capacity-20261211/compare.py` → [zg-output-capacity-20261211/compare.py.txt](zg-output-capacity-20261211/compare.py.txt)

- `tmp/zg-output-capacity-20261211/output-capacity.patch` → [zg-output-capacity-20261211/output-capacity.patch.txt](zg-output-capacity-20261211/output-capacity.patch.txt)

- `tmp/zg-output-capacity-20261211/record.md` → [zg-output-capacity-20261211/record.md](zg-output-capacity-20261211/record.md)

- `tmp/zg-output-capacity-20261211/recover-27b.py` → [zg-output-capacity-20261211/recover-27b.py.txt](zg-output-capacity-20261211/recover-27b.py.txt)

- `tmp/zg-output-capacity-20261211/recover-27b.sh` → [zg-output-capacity-20261211/recover-27b.sh.txt](zg-output-capacity-20261211/recover-27b.sh.txt)

- `tmp/zg-output-capacity-20261211/run.py` → [zg-output-capacity-20261211/run.py.txt](zg-output-capacity-20261211/run.py.txt)

- `tmp/zg-output-capacity-20261211/run.sh` → [zg-output-capacity-20261211/run.sh.txt](zg-output-capacity-20261211/run.sh.txt)

- `tmp/zg-output-capacity-20261211/test-limit.patch` → [zg-output-capacity-20261211/test-limit.patch.txt](zg-output-capacity-20261211/test-limit.patch.txt)

- `tmp/zg-output-capacity-20261211/test-limit.sh` → [zg-output-capacity-20261211/test-limit.sh.txt](zg-output-capacity-20261211/test-limit.sh.txt)


### zg-qk-static-20261211

- `tmp/zg-qk-static-20261211/make-screen.py` → [zg-qk-static-20261211/make-screen.py.txt](zg-qk-static-20261211/make-screen.py.txt)

- `tmp/zg-qk-static-20261211/run.sh` → [zg-qk-static-20261211/run.sh.txt](zg-qk-static-20261211/run.sh.txt)

- `tmp/zg-qk-static-20261211/screen.hip` → [zg-qk-static-20261211/screen.hip.txt](zg-qk-static-20261211/screen.hip.txt)

- `tmp/zg-qk-static-20261211/screen.py` → [zg-qk-static-20261211/screen.py.txt](zg-qk-static-20261211/screen.py.txt)


### zg-qk-writer-20261211

- `tmp/zg-qk-writer-20261211/make-screen.py` → [zg-qk-writer-20261211/make-screen.py.txt](zg-qk-writer-20261211/make-screen.py.txt)

- `tmp/zg-qk-writer-20261211/run.sh` → [zg-qk-writer-20261211/run.sh.txt](zg-qk-writer-20261211/run.sh.txt)

- `tmp/zg-qk-writer-20261211/screen.hip` → [zg-qk-writer-20261211/screen.hip.txt](zg-qk-writer-20261211/screen.hip.txt)

- `tmp/zg-qk-writer-20261211/screen.py` → [zg-qk-writer-20261211/screen.py.txt](zg-qk-writer-20261211/screen.py.txt)


### zg-qk-writer-generic-20261211

- `tmp/zg-qk-writer-generic-20261211/make-screen.py` → [zg-qk-writer-generic-20261211/make-screen.py.txt](zg-qk-writer-generic-20261211/make-screen.py.txt)

- `tmp/zg-qk-writer-generic-20261211/run.sh` → [zg-qk-writer-generic-20261211/run.sh.txt](zg-qk-writer-generic-20261211/run.sh.txt)

- `tmp/zg-qk-writer-generic-20261211/screen.hip` → [zg-qk-writer-generic-20261211/screen.hip.txt](zg-qk-writer-generic-20261211/screen.hip.txt)

- `tmp/zg-qk-writer-generic-20261211/screen.py` → [zg-qk-writer-generic-20261211/screen.py.txt](zg-qk-writer-generic-20261211/screen.py.txt)


### zg-qk-writer-integration-20261211

- `tmp/zg-qk-writer-integration-20261211/bench.py` → [zg-qk-writer-integration-20261211/bench.py.txt](zg-qk-writer-integration-20261211/bench.py.txt)

- `tmp/zg-qk-writer-integration-20261211/bench.sh` → [zg-qk-writer-integration-20261211/bench.sh.txt](zg-qk-writer-integration-20261211/bench.sh.txt)

- `tmp/zg-qk-writer-integration-20261211/candidate.patch` → [zg-qk-writer-integration-20261211/candidate.patch.txt](zg-qk-writer-integration-20261211/candidate.patch.txt)

- `tmp/zg-qk-writer-integration-20261211/compare.py` → [zg-qk-writer-integration-20261211/compare.py.txt](zg-qk-writer-integration-20261211/compare.py.txt)

- `tmp/zg-qk-writer-integration-20261211/prepare.py` → [zg-qk-writer-integration-20261211/prepare.py.txt](zg-qk-writer-integration-20261211/prepare.py.txt)

- `tmp/zg-qk-writer-integration-20261211/qualify.sh` → [zg-qk-writer-integration-20261211/qualify.sh.txt](zg-qk-writer-integration-20261211/qualify.sh.txt)

- `tmp/zg-qk-writer-integration-20261211/record.md` → [zg-qk-writer-integration-20261211/record.md](zg-qk-writer-integration-20261211/record.md)

- `tmp/zg-qk-writer-integration-20261211/run.sh` → [zg-qk-writer-integration-20261211/run.sh.txt](zg-qk-writer-integration-20261211/run.sh.txt)

- `tmp/zg-qk-writer-integration-20261211/screen.hip` → [zg-qk-writer-integration-20261211/screen.hip.txt](zg-qk-writer-integration-20261211/screen.hip.txt)

- `tmp/zg-qk-writer-integration-20261211/screen.py` → [zg-qk-writer-integration-20261211/screen.py.txt](zg-qk-writer-integration-20261211/screen.py.txt)

- `tmp/zg-qk-writer-integration-20261211/summarize.py` → [zg-qk-writer-integration-20261211/summarize.py.txt](zg-qk-writer-integration-20261211/summarize.py.txt)

- `tmp/zg-qk-writer-integration-20261211/trace.patch` → [zg-qk-writer-integration-20261211/trace.patch.txt](zg-qk-writer-integration-20261211/trace.patch.txt)

- `tmp/zg-qk-writer-integration-20261211/witness.patch` → [zg-qk-writer-integration-20261211/witness.patch.txt](zg-qk-writer-integration-20261211/witness.patch.txt)


### zg-refresh-20261211

- `tmp/zg-refresh-20261211/make-long-corpus.sh` → [zg-refresh-20261211/make-long-corpus.sh.txt](zg-refresh-20261211/make-long-corpus.sh.txt)

- `tmp/zg-refresh-20261211/normalized-final.log` → [zg-refresh-20261211/normalized-final.log.txt](zg-refresh-20261211/normalized-final.log.txt)

- `tmp/zg-refresh-20261211/numeric-baseline-header.md` → [zg-refresh-20261211/numeric-baseline-header.md](zg-refresh-20261211/numeric-baseline-header.md)

- `tmp/zg-refresh-20261211/numeric-grid-manifest.json` → [zg-refresh-20261211/numeric-grid-manifest.json.txt](zg-refresh-20261211/numeric-grid-manifest.json.txt)

- `tmp/zg-refresh-20261211/numeric-medium-27b-manifest.json` → [zg-refresh-20261211/numeric-medium-27b-manifest.json.txt](zg-refresh-20261211/numeric-medium-27b-manifest.json.txt)

- `tmp/zg-refresh-20261211/numeric-progress.md` → [zg-refresh-20261211/numeric-progress.md](zg-refresh-20261211/numeric-progress.md)

- `tmp/zg-refresh-20261211/pairs.py` → [zg-refresh-20261211/pairs.py.txt](zg-refresh-20261211/pairs.py.txt)

- `tmp/zg-refresh-20261211/record.md` → [zg-refresh-20261211/record.md](zg-refresh-20261211/record.md)

- `tmp/zg-refresh-20261211/render-numeric-tables.py` → [zg-refresh-20261211/render-numeric-tables.py.txt](zg-refresh-20261211/render-numeric-tables.py.txt)

- `tmp/zg-refresh-20261211/report-normalized.py` → [zg-refresh-20261211/report-normalized.py.txt](zg-refresh-20261211/report-normalized.py.txt)

- `tmp/zg-refresh-20261211/report-numeric.py` → [zg-refresh-20261211/report-numeric.py.txt](zg-refresh-20261211/report-numeric.py.txt)

- `tmp/zg-refresh-20261211/resume-27b.py` → [zg-refresh-20261211/resume-27b.py.txt](zg-refresh-20261211/resume-27b.py.txt)

- `tmp/zg-refresh-20261211/resume-27b.sh` → [zg-refresh-20261211/resume-27b.sh.txt](zg-refresh-20261211/resume-27b.sh.txt)

- `tmp/zg-refresh-20261211/resume.py` → [zg-refresh-20261211/resume.py.txt](zg-refresh-20261211/resume.py.txt)

- `tmp/zg-refresh-20261211/resume.sh` → [zg-refresh-20261211/resume.sh.txt](zg-refresh-20261211/resume.sh.txt)

- `tmp/zg-refresh-20261211/run-large.py` → [zg-refresh-20261211/run-large.py.txt](zg-refresh-20261211/run-large.py.txt)

- `tmp/zg-refresh-20261211/run-large.sh` → [zg-refresh-20261211/run-large.sh.txt](zg-refresh-20261211/run-large.sh.txt)

- `tmp/zg-refresh-20261211/run-medium.py` → [zg-refresh-20261211/run-medium.py.txt](zg-refresh-20261211/run-medium.py.txt)

- `tmp/zg-refresh-20261211/run-medium.sh` → [zg-refresh-20261211/run-medium.sh.txt](zg-refresh-20261211/run-medium.sh.txt)

- `tmp/zg-refresh-20261211/run.py` → [zg-refresh-20261211/run.py.txt](zg-refresh-20261211/run.py.txt)

- `tmp/zg-refresh-20261211/run.sh` → [zg-refresh-20261211/run.sh.txt](zg-refresh-20261211/run.sh.txt)


### zg-takeover-20261211

- `tmp/zg-takeover-20261211/profile-extended.sh` → [zg-takeover-20261211/profile-extended.sh.txt](zg-takeover-20261211/profile-extended.sh.txt)

- `tmp/zg-takeover-20261211/qk-geometry.py` → [zg-takeover-20261211/qk-geometry.py.txt](zg-takeover-20261211/qk-geometry.py.txt)

- `tmp/zg-takeover-20261211/record.md` → [zg-takeover-20261211/record.md](zg-takeover-20261211/record.md)

## Later completed candidate recipes

Snapshot of the separate lane at 07:07 UTC; candidate not yet accepted. These are retained evidence, not instructions to reapply overlays or rerun completed measurements. See the later recovery snapshot in the handoff.

- `zg-08-prefill-attribution-20261211/attribution.txt`
- `zg-08-prefill-attribution-20261211/bench.py.txt`
- `zg-08-prefill-attribution-20261211/bench.sh.txt`
- `zg-08-prefill-attribution-20261211/compare-abba.py.txt`
- `zg-08-prefill-attribution-20261211/paging.patch.txt`
- `zg-08-prefill-attribution-20261211/profile-original.patch.txt`
- `zg-08-prefill-attribution-20261211/profile-retry.log.txt`
- `zg-08-prefill-attribution-20261211/profile.log.txt`
- `zg-08-prefill-attribution-20261211/profile.patch.txt`
- `zg-08-prefill-attribution-20261211/profile.sh.txt`
- `zg-08-prefill-attribution-20261211/qualify-paging.sh.txt`
- `zg-08-prefill-attribution-20261211/record.md`
- `zg-08-prefill-attribution-20261211/selected-candidate.patch.txt`
- `zg-08-prefill-attribution-20261211/summarize.py.txt`
- `zg-08-prefill-attribution-20261211/wire-probe.py.txt`
- `zg-08-prefill-attribution-20261211/wire-probe.sh.txt`
- `zg-08-prefill-attribution-20261211/witness.patch.txt`
