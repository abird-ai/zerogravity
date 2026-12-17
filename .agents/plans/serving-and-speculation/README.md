Author: Project owner
Co-authors: GPT-6
Owner: @pvl

# Native serving and request scheduling

Current P12-B7: opt-in CUDA B2/B4/B8 HTTP prompt-tail/decode waves execute the
original native full-model ForwardPlan. Same-source eligible decode
rows share immutable weights; each retains its own SessionAuthority,
StateRoot, causal frontier, device packet and physical leases. Unequal
decode frontiers use native row-specific RoPE/KV/attention. Unmatched rows and
multi-token prefill use the accepted B1 GPU path. Default batch mode
remains `interleaved`.

Approved original Qwen3.5 0.8B/2B passed real release JSON/SSE,
trained EOS, unequal output limits, disconnect/survivor/replay and
internal CPU/B1 exact packets/all42 state domains. The earlier native
B2/B4/B8 engine diagnostics retain full248320-logit acceptance;
HTTP qualifies native B2/B4/B8, including actual later-arriving requests
sharing a native cohort at different frontiers. Opt-in bounded token-ID,
publication and delivery observations preserve distinct clock boundaries.
Paged state, full-prefix native GPU prefill, original-HF numerical
compatibility and matched vLLM performance remain open.
Exact scopes: [TODO.md](TODO.md), [FUSED_GPU_BATCHING.md](FUSED_GPU_BATCHING.md).

## Target-verified decoding

The [exact execution design](../cpu-gpu-optimization/EXACT_EXECUTION.md)
defines observable results and measurements. [Serving work](TODO.md#exact-speculative-baseline)
owns the verifier. Native MTP and an external draft differ in where proposals
come from. Both use the same target authority as prompt lookup.

### Current boundary

[Run policy](../../../crates/zerogravity-core/src/run_policy.rs) parses
Auto, Off, Mtp and Draft. [Local run](../../../crates/zerogravity/src/run.rs)
refuses required speculation. Preserve that refusal for each unqualified
strategy and leave Auto at ordinary K=0 until qualified and beneficial.
The [private Qwen BF16 diagnostic](TODO.md#exact-speculative-baseline) binds
one trained MTP layer on the approved indexed source and checks its proposal
with the ordinary target. It does not qualify public MTP. Independent cohort
rows and multirow prefill with a terminal readout do not supply causal
verification logits for every position.

### Independent later work

Keep this track parked until separately requested. Ordinary target execution
has no dependency on this verifier or any proposer. When resuming, reuse
the checked private CPU implementations and the [measured scopes](TODO.md#exact-speculative-baseline).

| Existing code | Resume from |
| --- | --- |
| [Suffix lookup](../../../crates/zerogravity-core/src/speculation.rs) | Borrow request-local history. Maintain scope, budget and no-match behavior |
| [Verification](../../../crates/zerogravity-model-qwen35/src/reference/state/verification.rs) | Ordered, compact and paired paths stage a private host sequence. Only `PreparedGreedy::publish` exposes the checked readouts |
| [Qwen MTP](../../../crates/zerogravity-model-qwen35/src/reference/state/mtp.rs) | One trained layer on the supported source. Compare target domains to ordinary decode and the extra domain to the scalar MTP control |

At frontier t, target inputs through t−1 have been consumed. The pending
ID x[t] is known. The private MTP state stores the normalized target tap
h[t−1] and completed KV rows pairing h[i] with actual x[i+1] for i<t−1.
Use the pending ID with the retained tap at t−1 to propose x[t+1].
No MTP row exists before the first tap. The head cannot commit output.
The pair consumes x[t] and the proposal privately. Compare the first
target decision to that proposal. If accepted and another decision is
permitted, emit the proposal and target bonus, leaving the bonus pending.
On mismatch discard the tentative pair and replay x[t] once from the
original root. On stop/cap commit only the ordinary consumed frontier.
Respect the existing scalar fallback for short context or pressure.
Validate 42 target domains and separately the extra trained state on this
fixture. Do not hardcode those counts into scheduling.

For a later external draft, keep a separate source-bound root and leases.
Synchronize accepted prefix and correction once. Refuse incompatible
vocabulary, token IDs, special tokens or processor semantics without a
qualified mapping. Keep model-specific taps out of generic scheduling.
For an ordinary greedy verifier, accept the longest prefix equal to the
reference decisions. For seeded identity, replay the **target** sampler
on each valid prefix with its original state, processors and RNG consumption.
Predictions use separate state. Commit only the draws the ordinary path
would consume. No draw for a rejected future position may advance it.

A distribution-only alternative with normalized proposal q and target p
accepts a sampled y with probability min(1,p(y)/q(y)) where q(y)>0.
After rejection draw from max(p−q,0) normalized over supported tokens.
A zero residual mass should imply no rejection in exact arithmetic. Handle
finite-precision degeneracy explicitly. This algorithm does not guarantee
the same seeded sequence. Keep it separate from strict replay.

For each candidate depth K compare expected committed tokens per complete
cycle. Without stop/cap, with one correction or bonus, expected count is
1 + sum over j=1..K of P(first j proposals match). Use observed prefix
frequencies rather than assuming independent matches. Include prefill,
draft state growth, target verification, mismatch replay, publication and
delivery. At K=1 with acceptance a, a cycle beats ordinary decode only if
its measured mean time is less than (1+a) times ordinary step time under
matched conditions. Account separately for startup and end-of-request
effects. The existing 2K decode gain lost over a complete short request.
Keep K=0 eligible. Revisit wider trees, adaptive depth or shared historical
loads only where the full cost warrants them. Compare four arms only after
both paths are available. Run ordinary, reduction, speculation and combined.

### One bounded transaction

1. From the live session's committed frontier, reserve candidate capacity
   through existing scheduling and ResourceArbiter ownership. Limit K by
   remaining context, output budget, fair work and actual host/device fit.
   Keep immutable prefix pages shared and a private append tail via
   [paged state](../../../crates/zerogravity-core/src/paged_state.rs) where
   applicable. Account separately for GDN, convolution and other mutable state.
2. Compare proposed IDs with ordinary target choices conditioned only on the
   committed context and preceding matches. Reuse the current target readout
   if already available. Start with ordered private steps as the oracle.
   Next, verify a short causal chain in one traversal only for a qualified
   per-position readout and recurrent update order. Share historical KV tile
   loads across queries when each query retains its own original reduction,
   mask, position and visibility. Never see future or sibling candidates.
3. Stop at first mismatch, EOS, stop sequence or limit. For j matches, retain
   exactly the state after consumed inputs. Emit the target correction on
   mismatch or the next target choice after all matches if available and
   permitted. Preserve the ordinary pending-token convention. Feed that ID
   exactly once. An emitted ID need not yet have entered the cache.
4. Keep a bounded snapshot or replay from the last valid root for every
   accepted length 0..K. Restore KV, recurrent and convolution state, positions,
   index/lookup history, device feedback, sampler, grammar, stop and draft
   state where present. Truncating KV alone is insufficient. Avoid copying
   the whole prefix. Charge replay time and simultaneous live bytes.
5. Revalidate epoch, source, profile and cancellation after physical completion.
   Publish through the existing session authority and delivery/backpressure
   path. No rejected IDs, cache entries, usage or RNG advances escape. A stale
   attempt loses publication. Retire readers after completion and quarantine
   uncertain work. Refusal leaves the prior root retryable.

### Proposers and scheduling

Start with bounded prompt and generated suffix lookup scoped to one request.
No cross-tenant history or new model. Compare to Off including no matches.
For supported Qwen sources validate trained MTP tensors, exact hidden tap,
embedding, normalization, positions, projection, head binding and private
draft state against that checkpoint. Repeated draft steps cost time.
An external draft needs compatible token IDs and stops, admitted independent
weights and state. Keep both optional. Treat approximate compressed predictors
as drafts only. A learned model n-gram embedding is separate from retrieval.

Later, compare a small set of depths including zero by committed tokens per
whole cycle, accounting for drafting, verification, discarded work, restore,
output stalls and pressure on siblings. Back off on losses. Add trees only
if branches justify private state, ancestor-only attention and extra traffic.
For sampled replay use the ordinary processor order and target RNG, shadow
future draws privately and commit only reference consumption. Rejection
sampling that preserves the distribution alone is a different mode. Keep
unqualified grammar, tools, logprobs and sampling combinations on ordinary
execution or refuse an explicit incompatible request.

## Implemented: first OpenAI HTTP/CPU router slice

- **One process:** optional `zerogravity serve` feature on original Qwen3.5 GGUF CPU only. Each canonical model path loads once under one immutable SourceIdentity and ResourceArbiter lease. Multiple aliases share original bytes/tokenizer; each request owns an independent StateRoot.
- **HTTP/1.1:** loopback by default; explicit numeric network binds are supported with exposure advisories. Use a trusted network or TLS/auth proxy; detailed errors remain authenticated and loopback-only. Optional `ZEROGRAVITY_API_KEY`. `GET /health` exposes configured CPU admission-budget counters; `GET /v1/models`; `POST /v1/completions` and `POST /v1/chat/completions`. Reject user chat strings containing raw Qwen role delimiters.
- **Supported semantics:** greedy temperature 0, top_p 1, n 1 and zero penalties, bounded max_tokens or max_completion_tokens; plain string chat/content only. JSON/SSE with finish reason and optional usage; strictly reject unsupported sampling/tools/structured output/roles, duplicate JSON keys and HTTP framing ambiguities. **Not full OpenAI API parity.**
- **Concurrency:** finite CPU worker threads, per-worker round-robin quanta of ≤32 prefill tokens or one decode token, bounded active and queued requests. Distinct sessions share immutable weights. One configured host-resource ledger charges weight residency and per-request state/scratch. This is a configured budget, **not measured available physical RAM**.
- **Cancellation:** dropped request receivers stop future worker quanta, including queued tasks. HTTP disconnect and SSE keepalives with deadlines, bounded response backpressure. CPU worker session is released on completion. No GPU work launched.
- **Bounds:** default 2 workers × 2 active requests per worker, 16 queued per worker, 64 connections, 1 MiB JSON body, maximum configurable context 8192/output 512 tokens. Distinct long-context accuracy limits still apply.

## Run

From the repository root, with approved GGUF/config/tokenizer already present:

~~~bash
cargo run --release --locked --offline -p zerogravity-cli --features serve -- \
  serve --config examples/serving/qwen-cpu.yaml
~~~

Or explicit model and resource caps:

~~~bash
cargo run --release --locked --offline -p zerogravity-cli --features serve -- \
  serve --model qwen3.5-0.8b=target/models/qwen35-0.8b/model.gguf \
  --workers 2 --active-per-worker 2 --max-context 512 --max-output 32 \
  --host-mib 4096 --listen 127.0.0.1:8000
~~~

~~~bash
curl -s localhost:8000/v1/models
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"Hello!"}],"temperature":0,"max_tokens":8}'
~~~

Set configured host budget responsibly based on physical RAM and other host/cgroup workloads. The server does not automatically measure all OS headroom. With `ZEROGRAVITY_API_KEY` set, every request requires an Authorization Bearer token.

## Not implemented / next

- Paged KV/cache, full-prefix native GPU prefill, cross-machine load balancing and any vLLM goodput parity claim.
- All sampling/grammar/reasoning/tool/audio/image/video/embedding/provider-specific API shapes beyond the above bounded subset; real pipeline/media execution, multi-tenant shared context, hot reload or persistent sessions.
- Gemma4/Qwen3.8 trained execution, SSD model inference, exact trained 27B StateRoot or tokenizer support.

Next: qualify original-HF arithmetic in the same engine and bounded source streaming, then run matched pinned-vLLM workloads. Preserve independent per-request StateRoots, finite occupancy and original BufferLease completion; measure p50/p95 TTFT/true ITL, committed SLO goodput, fairness, memory and actual dispatch counts. Paged hybrid state and physical prefill/decode overlap remain open.

## Resident GPU OpenAI serving — accepted CUDA slice

- One `ResidentModel` per canonical GGUF; aliases share source.
  One independent `ResidentSession`/StateRoot per request and the
  existing physical service/queue/BufferLease readiness.
- Explicit `serve,cuda`, `serve,vulkan` or `serve,hip`. No CPU
  inference fallback. GPU greedy token feedback stays on the
  original device path; the host handles tokenization and text.
- One finite GPU worker, ≤8 active/16 queued. Default `interleaved`
  uses B1 graphs. Opt-in `--batch-mode fused` requires CUDA and
  active>=rows and `--batch-rows 2|4|8` (default2): matching-source
  decode rows use actual native multi-row kernels at independent frontiers.
  Prompt-tail grouping still requires matching frontiers.
  Other prefill uses ≤32-token B1 quanta;
  unmatched rows use B1. No padding stopped or blocked requests.
- Shared CPU/GPU output owner handles EOS, UTF-8, SSE, usage,
  backpressure/cancel. Credit-blocked GPU rows park before feedback
  with one retained packet; a 30s deadline bounds stalls. Ready-cohort
  cancellation discards every candidate before retrying survivors.
  Health distinguishes scheduler quanta, completed model-token work,
  actual kernel dispatches, native cohorts, committed roots and
  queued/active/canceled/error work; accepted output is not goodput.
- CUDA fail-fast prerequisite: `CUDA_PATH` contains runtime
  headers and CCCL device headers. Split installed Nix packages
  can be staged using `scripts/cuda-nix-include-view.sh`:
  link existing header paths; no SDK download/driver modification.

### Run qualified NVIDIA CUDA HTTP source

```bash
# Supply already-installed CUDA runtime and CCCL include directories
# as CUDART_INCLUDE and CCCL_INCLUDE; no packages are downloaded.
export CUDA_PATH="$(scripts/cuda-nix-include-view.sh \
  "$CUDART_INCLUDE" "$CCCL_INCLUDE" \
  "$HOME/.cache/abird/zerogravity/cuda-toolkit-view")"

# Put the locally installed NVIDIA driver and NVRTC library directories
# on LD_LIBRARY_PATH, then launch:
cargo run --release --locked --offline \
  -p zerogravity-cli --features serve,cuda -- \
  serve --config examples/serving/qwen-cuda.yaml
```

The GPU YAML profile specifies backend=cuda, workers=1,
active=2, context=512 and bounded provider/device memory.
Use your XDG cache root instead of HOME/.cache if configured.
See the CPU YAML example for unchanged CPU serving.
Local Renoir/gfx90c AMD launch hold remains intact.

### Initial interleaved evidence: RTX 3060 Laptop / CUDA, 19 Oct 2026

- Qwen3.5 0.8B: resident device model, HTTP 200, GPU-generated
  greedy token. Initial debug process readiness ~7.65s.
- Two requests, two aliases, one immutable source: both produced
  identical deterministic 2-token completions. 6 completed
  scheduling quanta, 3 source-compatible scheduling groups,
  4 successful model-forward API calls (NOT single kernel launches),
  0 failed, 0 fused, 0 active
  sessions after return. ~16.56s debug wall in first test.
- Disconnect while active: in-flight GPU step finished, session
  canceled and retired, no further launches; fresh session worked.
- `tools/serve-bench.py` tested 2 offered/2 complete SSE requests:
  4 usage-reported tokens, 20.02s debug wall, ~0.1998
  tokens/offered-second, p95 first streamed text ~19.78s.
  No pinned vLLM baseline or trained accuracy comparison;
  SSE chunk intervals are NOT verified per-token ITL.
- CUDA 12.9 split packages were already in Nix store. Vulkan
  builds/tests pass, but CubeCL exposed 0 usable local discrete
  adapters despite `vulkaninfo` seeing NVIDIA. No Vulkan physical
  acceptance, AMD launch or GPU reset performed.

Detailed implementation/acceptance contract: [FUSED_GPU_BATCHING.md](FUSED_GPU_BATCHING.md).

## Native CUDA B2 HTTP acceptance — P12-B5

Implementation: `2677d8b`.

Release tests over BOTH approved original models prove native
source-alias JSON/SSE, exact independent CPU text/usage, real trained
EOS stop with EOS excluded from usage, one terminal/usage/Done,
active disconnect, survivor and fresh replay. Internal real GPU
worker tests additionally compare compact token ID/max bits and all42
state domains against CPU and B1, B1↔native packet handoffs,
unequal output limits, cancellation before feedback/after Ready,
actual bounded-channel parking and final reservation0.

| Original source | Completed native cohorts | Native projections | Native sampler stages | Discarded Ready cohorts | Final active/queued/failed |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.5 0.8B | 9 | 1683 | 36 | 1 | 0/0/0 |
| Qwen3.5 2B | 8 | 1496 | 32 | 1 | 0/0/0 |

Cohort counts include actual completed work discarded before root
publication. They do not measure delivered tokens or throughput.
HTTP wire checks do not expose private StateRoot/lease contents;
those exact checks belong to the internal worker qualification.

For the optional native mode, use the same qualified CUDA environment
and resource caps, for example:

~~~bash
cargo run --release --locked --offline -p zerogravity-cli \
  --features serve,cuda -- serve --backend cuda --batch-mode fused \
  --model qwen3.5-0.8b=target/models/qwen35-0.8b/model.gguf \
  --workers 1 --active-per-worker 4 --max-context 512 --max-output 8 \
  --provider-mib 4096 --device-mib 5120 --listen 127.0.0.1:8000
~~~

## Pending: P12/P16/P22

1. Unequal frontiers, dynamic compatible refill
   and full-prefix GPU prefill; qualify additional trained profiles
   and backends before advertising them.
2. Device-resident paged hybrid KV + GDN/COW state, source-safe
   prefix reuse, physical admission and cancellation/quarantine.
3. Fair prefill/decode/media occupancy and safe overlap across
   GPU/host/SSD; no phantom memory credit.
4. Actual p50/p95 TTFT/token ITL, committed SLO goodput, fairness,
   memory and dispatch measurements against a genuine pinned,
   source/quant/tokenizer/hardware-matched vLLM V1 environment.
   Pinned vLLM0.31.0-cu129 V1 CUDA startup/compile/graphs and original
   HF0.8B warm smoke pass in an isolated immutable derived runtime.
   These runs do not establish a matched comparison or numerical parity.

Earlier B0/B1/A1/B2 operator and serialized-cohort evidence is retained
in [FUSED_GPU_BATCHING.md](FUSED_GPU_BATCHING.md); its historical
limitations are superseded only by the later named acceptance scope.

## Native CUDA B4/B8 — P12-B6

Both original0.8B/2B qualify actual CUDA HTTP rows2/4/8, unpadded
survivor regrouping, trained EOS and disconnect/replay. Internal worker
and real lease-pressure tests preserve exact CPU/B1 packets/logits/all42
and final reservation0. Only checked prelaunch capacity refusal retries
smaller bands; other errors preserve the original fence/quarantine.
Cold-load cleanup physically releases retired allocator pools.

Use `--batch-rows 8 --active-per-worker 8` with the qualified CUDA command.
Default rows2/interleaved mode remain unchanged. Exact acceptance and
remaining scope: [FUSED_GPU_BATCHING.md](FUSED_GPU_BATCHING.md).

## Unequal decode frontiers and token observations — P12-B7

Both approved original0.8B/2B sources pass full248320-logit/all42-state
CPU/B1/native comparisons at B2/4/8 and mixed frontiers through511.
Eight fresh release worker and six actual HTTP tests cover both models,
including a later-arriving short request joining native decode at a
separate frontier. Pressure and actual unknown-completion quarantine
probes also pass. Prefill tails still require matching frontiers.

`--enable-per-request-metrics` plus `return_token_ids:true` opts into
bounded token IDs, producer frontier/native publication membership and
separate commit/queue/socket-write observations. This does not establish
standard scheduler-origin timing, true ITL for grouped client arrivals,
source-correct SLO goodput or matched vLLM performance. Exact scope and
remaining work: [FUSED_GPU_BATCHING.md](FUSED_GPU_BATCHING.md).


## Serialized benchmark provider ownership

`tools/serve-compare.py --provider-lifecycle SPEC.json` optionally starts and
stops one fresh owned provider per ABBA/BAAB sample. The strict spec in
[serve-lifecycle.py](../../../tools/serve-lifecycle.py) binds direct argv,
source/runtime/tokenizer/profile/policy/cap declarations and finite deadlines.
Use `--lifecycle-output-dir` to choose private logs/receipts. An existing
listener or incomplete cleanup refuses the next launch.

`warmed_process` performs one unmeasured request per fresh process;
`cold_process` omits it. Neither policy evicts or attests OS/storage/device
cache coldness. Real ZG and pinned-vLLM GPU startup/warmup/teardown passed
serially and returned telemetry to baseline. Their source profiles remain
unmatched; performance and independent long-context numerical acceptance
remain open. See [numerics-and-context](../numerics-and-context/TODO.md).
