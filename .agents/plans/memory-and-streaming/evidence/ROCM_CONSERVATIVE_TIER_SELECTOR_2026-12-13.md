# H3e — conservative idle tier selection (13 Dec 2026)

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Recovered H3c: 60/60 paired HTTP outputs exact across 120 requests/12
lifetimes. H3d measured costs and original tests/docs are signed at
db67b420; no duplicate qualification change was retained.

## Candidate

Exact overlay based on db67b420ee81005c6d4a36c9b9fa70c7fcd9a0f7:
`tmp/zg-tier-choice-recovery-20261213/candidate.patch`, SHA256
`32f9c1cbe749dce12c454910ca2c4cd159b89eafffc5717085db18c245cf9b20`.
Extract the existing resident restore path; tentative exact lookup requires
a minimum aligned frontier and changes no publication/historical state on
miss. Only opt-in idle SSD restore with aligned Reference64 frontier
8192..16320 may choose the compatible resident prefix one 64-token chunk
shorter. Original scope/identity, cancellation, fork and reuse rules remain;
otherwise original SSD and resident fallback. No index, scoring framework,
new knob, live SSD I/O, default policy or kernel change.

## Physical and HTTP evidence

Original Qwen3.5 0.8B/2B BF16, X2 HIP, paged128 Reference64. Candidate
188/188 full logits and 68/68 full-state checks exact. For the 64-token
competing case median restore+prefill/readout ms, prior H3d SSD vs candidate:
0.8B 8192 116.669→51.57; 16320 204.37→71.74; 2B 8192 127.57→80.58;
16320 216.15→101.70. Larger gaps, SSD-only and RAM+SSD controls unchanged.
Existing real 2048 placement guards both models passed: revoke, replace,
expire, cancel, host refusal, selected skip, exact retry, retirement.
Those guards exercise existing transfer paths, not a new 8K interleaving.

Actual frozen HTTP prefix 8197 tokens, shorter request 8145, common
aligned 8128 verified using each real tokenizer. Normal admission creates
4 resident/1 RAM/1 SSD roots before revisit. Same 6-entry LRU, target2,
host128MiB/SSD512MiB, context18432, active/cohort8, natural EOS, same
device24GiB/host16GiB budgets. All 12/12 paired outputs exact; 24 measured
requests across four complete lifetimes. Only selected revisit executes
64 extra tokens. All physical and HTTP runs return VRAM to 283406336.

| Model | Previous cached / TTFT ms / steps | Candidate cached / TTFT ms / steps | SSD restores |
|---|---|---|---|
| 0.8B | 8192 / 146.828 / 132 | 8128 / 63.798 / 196 | 1→0 |
| 2B | 8192 / 160.356 / 74 | 8128 / 130.669 / 138 | 1→0 |

Single matched revisits, not statistical throughput evidence. 0.8B total
elapsed 1.795→1.701s; 2B 1.795→2.163s. Do not claim decode gain.

## Gate and checkpoint

13/13 exact-source workspace phases passed:
source, gpu, cpu, sdk, cache, references, cpu-product, serving, native-protocol, native-ui, acquisition, portable-release, tooling.
All workspace phases passed across original and resumed runs.
The original full gate timed out during acquisition. A system-toolchain
retry was cancelled because it rebuilt dependencies, and a Nix invocation
without required feature flags failed before tests. Resumed using the
repository Nix environment and mandatory private network isolation.
Two initial incomplete/empty test harness invocations (missing model/profile
arguments) are excluded; corrected physical and HTTP audits above are complete.
Scratch path above on L5 and X2: `gate.log`, `gate-resume-nix-enabled.log`,
`run.log`, `guards.log`, `http-baseline.log`, `http-candidate.log`,
`http-summary.json`, `audit.py`. Candidate CLI SHA256
940401061d1bf3352204bb71c6aad394f5656044ffafdf6e099bb0606eac8a44.
Baseline CLI SHA256
2d6ec7a5df489dbc15cdb5a7b2697f7081e625fc871a81c6b093d06ac084a8ef.

## Next

After the candidate gate, qualify size/reclaimable-byte/recompute-value
selection at equal actual capacity. Start with existing bounded subset
retirement gains in resident_text/retention.rs; shared backing counted once,
live/pinned excluded. Measure heterogeneous root sizes and competing reuse
before changing victim rank. No new refcount/index; keep cold sufficient
selection as control. Then frequency/admission/scan resistance, separate
tier controls only when useful. CUDA/27B/full Long/Extended remain open.
Kernel6a0bf4eb parked. No upstream push or default changes.
