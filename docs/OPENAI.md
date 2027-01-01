# Local OpenAI-compatible inference

ZeroGravity exposes a bounded, capability-gated subset of the OpenAI
inference API. Protocol adapters are not model capabilities: loading a text
model does not grant embeddings, speech or image generation. Discovery and
admission resolve the actual ready registration. No inference request
downloads a model or silently changes backend.

## Start a local server

Build with the `serve` feature and an appropriate native model/backend.
For an already available compatible GGUF:

```sh
zerogravity serve --model local=./model.gguf --listen 127.0.0.1:8000
```

For Qwen3.5 0.8B Q8_0 on Linux ROCm, keep the matching original
`config.json` and `tokenizer.json` next to the GGUF. For example:

```sh
zerogravity serve --offline --model local=./Qwen3.5-0.8B-Q8_0.gguf \
  --backend rocm --workers 1 --active-per-worker 1 --no-prefix-cache \
  --max-context 512 --max-output 8 --device-mib 8192
```

Linux gfx1151 accepts 512–32,768 context positions in steps of 256,
subject to model geometry and memory admission. This is a configuration
limit, not a tested prompt length for every file. Set `--max-output` between 1 and the
configured context length and allow room for the prompt.
The last selected token is returned without another forward, so the
worker checks `prompt_tokens + max_tokens - 1 <= max_context`.
Other GPU GGUF routes still require 512 positions. The same ROCm
command works with `Qwen3.5-0.8B-Q4_K_M.gguf` (Q4_K/Q5_K projections,
Q6_K embedding and tied head). The mixed Q4_0 file with a Q8_0
embedding and head was checked at 512 only.

For packed GGUF on gfx1151, use `--active-per-worker 4 --cohort-width 4`
on one worker to let ready requests share decode projections and greedy
selection. Choose 2, 4 or 8, no larger than the active limit. Keep prefix
caching off. Each request retains its own position, attention and recurrent
state. Prompt processing still uses up to 32 positions of one request per
turn. The worker does not wait to fill a group. If private drafts and
readouts do not fit together, it tries a smaller group before launching.
Omit the override to keep the default schedule.

For the published Unsloth Qwen3.5 0.8B and 2B `UD-IQ2_XXS` and
`UD-Q2_K_XL` mixes, use the matching sidecars for that size. Both CPU
and gfx1151 completed short [raw requests](../.agents/plans/serving-and-speculation/TODO.md#serving-and-speculation)
with `--max-context 512 --max-output 32`. Output quality varies: the
0.8B IQ2_XXS file did not answer the test prompt within eight tokens.
The [Majipa Q1_0 and IQ1_M files](MODELS.md#text-generation) also ran
at both sizes, but none followed the instruction. On gfx1151, with
`--max-context 8192 --max-output 1024`, 0.8B Q1_0 served 8,184 + 9,
and 0.8B Q8_0 served 37 + 513. With `--max-context 16640`, Q1_0
also served 16,389 + 8 (6 GiB host and 24 GiB device budget). The output
was whitespace. These are separate limits checks, not quality or
throughput results.

On gfx1151, all six tested 2B GGUF files served 8,191 input tokens
plus two output tokens and refused a third with `context_overflow`.
At 0.8B the five files other than Q1_0 passed the same check. The newer
8K runs used 6,144 MiB host and 24,576 MiB device limits, not measured
memory requirements. With the same budgets, no prefix cache and
`--max-context 18432 --max-output 256`, Q4_K_M served 16,389 tokens of
engineering prose. The 0.8B model generated 256 tokens; 2B stopped
naturally after 86. At 16,640 capacity both sizes of UD-IQ2_XXS,
UD-Q2_K_XL and IQ1_M, plus 2B Q1_0, completed the same input with
32 generated tokens. Some results were repetitive.

On Linux CPU, use `--backend cpu --host-mib 6144 --workers 1`
with `--active-per-worker 1 --no-prefix-cache --max-context 18432 --max-output 128`.
Both sizes of Q8_0, Q4_K_M, UD-IQ2_XXS, UD-Q2_K_XL, Q1_0 and IQ1_M
served the same 16,389-token input. The 0.8B Q8_0 and Q4_K_M runs
returned 128 tokens, the others 32. The one-bit files produced
repetitive text or whitespace. A successful request does not establish
answer quality.

For one-shot inference, see
[GGUF `run`](CLI.md#running-gguf-on-linux-cpu-and-rocm).

For **Qwen3.8 27B on CPU or ROCm**, put the original 27B `config.json` and
`tokenizer.json` alongside the [tested GGUF](MODELS.md#text-generation).
The following settings served short `/v1/completions` requests with
both `UD-IQ2_XXS` and `UD-IQ1_M`. The host budget includes the full
weight file, tokenizer and session state. It is not a minimum RAM estimate.

```sh
zerogravity serve --offline --model local=./Qwen3.8-27B-UD-IQ2_XXS.gguf \
  --backend cpu --workers 1 --active-per-worker 1 --no-prefix-cache \
  --max-context 512 --max-output 16 --host-mib 9728
```

On Linux gfx1151, use `--backend rocm --device-mib 24576` instead of
`--backend cpu` above. To set a separate provider limit, the older local
profile remains available. It takes paths, not model names. These limits
are budgets, not measured memory requirements.

```sh
zerogravity serve --model local=./Qwen3.8-27B-UD-IQ2_XXS.gguf \
  --backend rocm --source-profile gguf --workers 1 --active-per-worker 1 \
  --max-context 512 --max-output 16 --host-mib 9728 --no-prefix-cache \
  --provider-mib 20480 --device-mib 24576
```

### Managed indexed and Qwen4 text on Linux

Select a [cached indexed original](MODELS.md#original-bf16--safetensors) or
[paired Qwen4 snapshots](CLI.md#qwen4-text-snapshots). Run one server at a
time. `CACHE` below is the absolute managed root containing both Qwen4
manifests. Omit `--cache` for the default XDG root.

```sh
zerogravity serve --offline --model local=qwen3.5-2b --backend cpu \
  --workers 1 --active-per-worker 1 --host-mib 4096 --max-context 512 --max-output 128

zerogravity serve --offline --model local=qwen4-35b-a3b-q4 --cache "$CACHE" \
  --backend rocm --workers 1 --active-per-worker 1 --host-mib 4096 \
  --max-context 512 --max-output 128
```

For the original Qwen3.5 0.8B and 2B on CPU, the worker can share
weight reads across up to eight prompt positions. Both served 8,193
input tokens plus 32 generated tokens with `--host-mib 6144 --max-context 9216`
and `--no-prefix-cache`. These are tested limits, not minimum requirements.

Use `--backend cpu` for Qwen4 CPU. Explicit ROCm on gfx1151 rechecks the
selected PCI device and available memory after authentication. By default
it uses available local VRAM after headroom and runtime space. It reserves
state for all active slots and one turn, then places shared projection
weights, expert stacks and lookup tables on the GPU. Set `--device-mib`
to cap the envelope. Matrices that don't fit stream in verified windows;
smaller budgets can substantially increase latency. Startup reports resident
weight bytes and the source bytes left to stream, not cumulative traffic.
Qwen4 ROCm accepts up to 32,768 positions, including feedback.
Allow `prompt_tokens + max_tokens - 1` positions. The loader checks
whether the active sessions fit together. These are admission budgets,
not whole-process memory measurements. Use one direct model and one
worker. Omit `--source-profile`, `--cohort-width` and prefix retention.

For two concurrent requests, set `--active-per-worker 2` on that worker.
With indexed 0.8B and 2B BF16 weights resident in host memory, the CPU
worker can prepare prompt positions ahead for each request if the host
budget covers all active slots. It still commits one position per turn.
Two ready decode requests can share feed-forward and output projections,
even at different positions. Each keeps its own attention and recurrent
state. A lone request does not wait for a partner. If the two drafts
cannot fit together, the worker tries them separately. The mixed Torch 27B CPU and Qwen4 routes
interleave requests. The 27B CPU worker reads each matrix window for
up to eight prompt positions per turn. Qwen4 CPU GGUF shares verified
weights across slots when the host budget permits. More slots can reduce
weight residency and increase gaps between streamed tokens. With one active
slot, Qwen4 ROCm takes up to 128 prompt positions per turn when all weights
are resident, or 32 with streamed weights. Multiple slots share the worker
in turns of up to eight positions. Each turn uses one request's own history. Add
`--max-pending-requests 1` to allow one more request to wait. A full queue
returns HTTP 429 `queue_full`. If a queued client disconnects, a new request
can reuse its slot before the worker finishes the current turn. This does
not free an active request's slot or bypass memory admission.

On Qwen4 Q4, `--max-context 16384 --device-mib 4096` and
`--max-context 32768 --device-mib 8192` each supported two active short
requests and a queued peer. These checks cover capacity and cancellation,
not a populated 16K or 32K prompt.
If an SDK `stream_blocking()` consumer falls behind, a full output buffer
pauses that request only. Resume reading or cancel it. If the buffer stays
blocked for 30 seconds, the scheduler reports `backpressure_timeout`.

```sh
curl http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"local","prompt":"The capital of France is","max_tokens":2,"temperature":0}'
```

For `/v1/chat/completions`, Qwen4 uses a fixed reasoning frame. Hidden tokens
count in `usage.completion_tokens_details.reasoning_tokens` and consume the
output limit. If `finish_reason` is `length` with an empty answer, increase
both the server and request limits. Windowed inference can exceed interactive
timeouts; a short successful request is not a latency guarantee.

### Cached 27B Q4 and Q8 on Linux CPU and ROCm

For `UD-Q4_K_M` or `Q8_0`, use a complete cached snapshot with one weight
file and matching original `config.json` and `tokenizer.json` under their
respective roles. Set `SNAPSHOT` to that snapshot’s digest, not a file hash
or a component digest. These settings served a five-token prompt and two
output tokens on each file:

```sh
zerogravity serve --offline --model local="$SNAPSHOT" --backend cpu \
  --workers 1 --active-per-worker 1 --no-prefix-cache \
  --max-context 512 --max-output 8 --host-mib 4096
```

For ROCm on gfx1151, select one snapshot explicitly. Do not add the
local-file `--source-profile` or `--provider-mib` flags:

```sh
zerogravity serve --offline --model local="$SNAPSHOT" --backend rocm \
  --workers 1 --active-per-worker 1 --no-prefix-cache \
  --max-context 512 --max-output 8 --host-mib 4096 --device-mib 49152
```

Linux CPU `run` and `serve` use authenticated rows when the cached weight exceeds
the host limit. Each active CPU request reserves one KV history at the
configured context length, even for a short prompt. Reduce `--max-context`
or `--active-per-worker` if simultaneous requests exceed the host budget.
With one model, one worker and one active slot, CPU serving can use spare
host memory to retain verified matrices and process up to 512 prompt
positions per scan. Reducing the budget can increase repeated reads.
Shared workers use shorter turns and do not prefill this weight cache.
ROCm uploads cached GGUF in verified windows but still
requires room for the full resident model, state and workspace on device.
The tested budgets are not minima. `auto` does not select ROCm for GGUF.
Both [CLI runs](CLI.md#running-gguf-on-linux-cpu-and-rocm) and HTTP requests
used complete snapshots, not bare file paths. For two active requests and
one queued request, change both examples to `--active-per-worker 2
--max-pending-requests 1 --max-context 2048 --max-output 128`. Both files
on both backends returned `429 queue_full` on overload and finished two
short requests after a streaming client disconnected. This checks live
sessions, not a populated 2K prompt.

At `--host-mib 4096` on CPU, Q4 also admitted two active requests at
`--max-context 8192`. At `--max-context 16384`, both Q4 and Q8 admitted
one active request and refused a second with `503 host_budget`. The
original request finished and a retry succeeded. These limits describe
reserved capacity, not the number of prompt tokens processed.

For opt-in ROCm decode batching, keep the above 2,048 context and use
`--active-per-worker 4 --cohort-width 4 --max-pending-requests 1`.
On gfx1151, both cached files shared projections and sampling across
pairs of requests with different histories. Four is a ceiling, not a
minimum. The CPU examples do not accept this option.

### Embedding and listener settings

The same runtime can be embedded through the Rust SDK's
`Runtime::server()` / `serving::ServerBuilder`. The CLI, SDK and local
control UI share the original model and resource owners. Cold
`serving::openai::Endpoint::require_implemented()` reports protocol-family
availability only; it does not establish a loaded model, listener or
qualified execution.

The inference listener defaults to loopback. Explicit numeric binds such as
`--listen 0.0.0.0:8000`, `--listen '[::]:8000'` or a specific interface are
supported across the CLI, control UI and SDK. Use the host's reachable IP
rather than a wildcard as a client destination. Set `ZEROGRAVITY_API_KEY`
on the host before starting it to require bearer authentication. Control
authentication is separate. Network listeners use plaintext HTTP; use a
trusted network or a TLS/auth reverse proxy for untrusted access. Detailed
error responses remain authenticated and loopback-only.

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local-key",  # use the configured key when authentication is enabled
)
models = client.models.list()
response = client.responses.create(
    model="local", input="Explain resource ownership briefly.",
    store=False, temperature=0, max_output_tokens=64,
)
print(response.output_text)
```

### Discover the listener in Pi

Use the inference URL printed by **Serve** (including `/v1`), not the Web
control URL. In Pi Web’s provider editor select **OpenAI Responses**, discover
models, select the entries you want to add, and save. Pi Web 0.19 marks an
already configured ID as selected and does **not** refresh its saved fields.
For a stale digest entry, either edit its display name, text input, reasoning
and limits in Pi, or remove just that Pi model entry and add it again through
discovery. This does not unload the model from ZeroGravity. `GET /v1/models`
returns the IDs the listener actually routes. An exact cache digest can be
the ID; its `name`, when available, is a display label. Keep sending the `id`. To choose an explicit API ID, start
with `zerogravity serve --model qwen=qwen3.5-0.8b` on a compatible host with
the model cached.

Text routes report their context and output limits. Configure Pi for text input,
reasoning off and no tools; do not use cloud-model defaults such as a 16K output
budget. Pi Web **Test** requests 16 output tokens, so the configured listener
must allow at least 16. On an older binary that rejects `prompt_cache_key`,
`compat.promptCacheKeyMode: "disabled"` omits the hint. Explicit reasoning,
function tools, and image input are not implemented by this text route.

## Supported surface

The scope below is the qualified subset as of the November 27, 2026
compatibility closeout. Wire support and learned-model qualification are
separate.

| Family | Routes and supported wire behavior | Actual execution / qualification |
| --- | --- | --- |
| Health | GET `/health` | Native diagnostic object, not an OpenAI object |
| Models | GET `/v1/models`, GET `/v1/models/{id}` | Ready served aliases; no remote or cache search |
| Responses | POST `/v1/responses`; text JSON/SSE, foreground and background, exact input count at POST `/v1/responses/input_tokens` | Original semantic text/template/receipt; actual cached Qwen SDK parity |
| Response resources | GET/DELETE `/v1/responses/{id}`; POST `.../cancel`; GET `.../input_items`; bounded background stream replay | Listener-local records; cancellation only for eligible background work |
| Conversations | POST `/v1/conversations`; GET/POST/DELETE `.../{id}`; GET/POST `.../{id}/items`; GET/DELETE `.../items/{item_id}` | Bounded text context, pagination and atomic terminal append; no retained decoder |
| Chat Completions | POST `/v1/chat/completions`; ordered text messages, JSON/SSE and optional final usage | Qualified text routes, actual SDK parity |
| Legacy Completions | POST `/v1/completions`; single raw text prompt, JSON/SSE and optional final usage | Same original text runtime |
| Embeddings | POST `/v1/embeddings`; string/strings or ID sequence/sequences; float or little-endian F32 base64 | Explicit eligible encoder adapters; source-bound synthetic BERT fixture + actual SDK; trained MiniLM parity and built-in public eligibility open |
| Transcriptions | POST `/v1/audio/transcriptions`; multipart WAV, JSON or text | Explicit eligible speech adapter; actual learned Gemma 4 E2B synthesized-utterance reference and SDK test; built-in candidate native-only |
| Translations | POST `/v1/audio/translations`; multipart WAV, English target JSON or text | Separately eligible translation adapter; actual learned Spanish-to-English synthesized-utterance reference and SDK test; built-in candidate native-only |
| Realtime | WebSocket `/v1/realtime?model={id}`; text session update, user item creation, response generation/deltas/done/cancel | Explicit eligible ordinary CPU Qwen text route; actual SDK/native parity and controlled lifecycle tests |
| Speech synthesis | POST `/v1/audio/speech` | Unsupported; no qualified learned synthesizer |
| Images | POST `/v1/images/generations`, `/edits`, `/variations` (under `/v1/images`) | Unsupported; no qualified learned image generator |
| Voice Realtime / WebRTC | Audio buffers, VAD, voice output, calls/client secrets, WebRTC | Unsupported; finite speech tasks are not a streaming voice pipeline |

### Text, resources and bounds

Ordinary supported text uses deterministic greedy execution and the
selected model's own tokenizer/template. Raw legacy completions and typed
chat input are distinct. Responses supports the accepted text items,
instructions, metadata, conversation and previous-response references.
Unsupported active sampling, structured output, tools, hosted tools,
reasoning controls, arbitrary media, logprobs and other unsupported
parameters refuse rather than being silently ignored. Neutral accepted
controls do not grant additional capabilities. A bounded `prompt_cache_key`
is an optional routing hint, not authority to store or share prompt state;
Responses accepts `reasoning: {"effort":"none"}` as no request for reasoning.
Input counts and terminal
usage reflect the actual selected model; length-limited generation is
reported as incomplete or `finish_reason: "length"`, not a complete answer.

Protocol records are bounded by count, bytes, expiry and the original host
admission. They are listener-local, not durable model state or KV sessions.
`store: false` avoids ordinary foreground retention; a background operation
may need a bounded temporary polling/replay record. Conversations retain
only the accepted protocol items and append after the original terminal
receipt. Cancel, disconnect, listener shutdown and retirement use the
original request owner. Background work that is explicitly listener-owned
survives its creation connection and is joined at shutdown.

### Speech and Realtime

Finite speech accepts RIFF/WAVE PCM16 little-endian mono at 16 kHz, within
both transport and model limits. Only JSON or plain text is supported;
custom language/prompt, nonzero temperature, timestamps, diarization,
arbitrary codecs and streaming refuse. English translation returns only
the validated target text. JSON translation follows the SDK Translation
schema (text only); internal accounting retains the actual generated source,
target and stop tokens. A length terminal refuses as incomplete.

Text Realtime is a single connection-local conversation with bounded
history, one active response and explicit cancellation. Sessions select
one exact registered model; no silent retarget after replacement. Only
completed valid assistant turns enter the local history. Cancelled,
failed and length-limited turns do not append assistant history. Session
settings and output are text-only; this is not voice, VAD, session
resumption or a latency guarantee. See the SDK's `realtime.connect`
with the same local base URL and a qualified model alias.

### Original-source GPU serving policy

Ordinary original-source Qwen routes use the same admitted resident
preparation as the Rust SDK. For an already verified cached snapshot on
a supported ROCm device:

~~~sh
zerogravity serve --offline --model local=qwen3.5-0.8b \
    --backend rocm --numerical native --active-per-worker 8 \
    --max-context 1024 --max-output 128
~~~

The native arithmetic profile is explicit; source arithmetic remains the
default. Cohort width is automatic when omitted: the current aligned
native ROCm route selects 8 for active capacity 8 or more, 4 for
4–7, 2 for 2–3 and sequential execution for a single slot. CUDA retains
its existing capacity-aware smart preparation. Use
`--cohort-width auto|0|2|4|8` to override a profile (0 is sequential,
2 is ROCm only); unsupported or unfitted plans refuse. The configured
active-session count and actual cohort widths are separate from client
concurrency. No change to the original explicit SDK profile semantics.

For a controlled ROCm comparison, optionally add --device-mib 24576
(24 GiB) and --headroom 0 to request that exact total device envelope
within actual allocator-reported available memory. An explicit envelope
does not silently shrink and includes the original context partition.
--device-mib auto restores live-capacity selection. The canonical
device envelope also applies to one local or cached GGUF on ROCm. Legacy
local diagnostic flags retain their original meaning. The typed
profile keys serve.cohort_width and serve.device_mib accept integers or
auto (or omit for automatic). The existing health/catalog and scheduler snapshots
report actual selected capacity and cohort width; an unsupported
capability or capacity is not silently promoted.

For matched measurements, verify the original source payload and
tokenizer independently (for example model verify on the selected
cached snapshot), use the same raw framed prompt/token IDs and actual
generation controls, and compare measured effective memory envelopes.
A utilization fraction is not itself a proof of equal capacity.
A caller-attested throughput ratio is not an independent parity grant.

### Resident prefix retention

Enable reuse explicitly on an authenticated listener (set
`ZEROGRAVITY_API_KEY` in the host environment). The listener's trusted
sharing scope is independent of cold model retention policy. Client
request fields never authorize shared state. Every authenticated listener
start issues a fresh scope, shared by that listener's text-producing
routes (including background Responses and qualified Realtime).
Stopping the listener closes ingress, cancels and joins its protocol
tasks, waits for its original queued/active producers to retire, and
then purges that scope's retained prefixes. Other listeners and direct
SDK scopes are not invalidated. Restarting a listener or reloading its
model starts with a cache miss; subsequent eligible requests can reuse
the new checkpoints. The model's admitted idle pool remains owned and
reusable until model retirement.

~~~sh
zerogravity serve --offline --model local=qwen3.5-0.8b \
    --backend rocm --numerical native --active-per-worker 8 \
    --max-context 18432 --max-output 128 --prefix-cache \
    --prefix-cache-policy lru --prefix-cache-entries 4 \
    --prefix-cache-idle-secs 300
~~~

Equivalent typed document settings:

~~~yaml
serve:
  prefix_cache: true
  prefix_cache_policy: lru
  prefix_cache_entries: 4
  prefix_cache_idle_secs: 300
~~~

- Policy: `auto` (native HIP LRU, CUDA FIFO), `lru`, `fifo`,
  `recompute`, `recompute-protected`, or `recompute-aged`. The recompute policies
  require original native ROCm 0.8B/2B with
  `--projection-arithmetic reference64` and resident-only retention
  (no RAM/SSD tiers). Recompute minimizes estimated lost replay tokens
  among sufficient groups after accounting for compatible surviving
  checkpoints, with LRU order breaking ties. It estimates one revisit
  per removed entry, not actual future latency.
  Recompute-protected additionally starts new roots on probation and
  gives actual successful reuses priority within a segment capped at
  half the admitted entries (rounded down). New successful reuses age
  the coldest protection out of that segment. Recompute-aged also
  ages protection after each admitted publication: only actually
  reused roots in the newest half of all entries remain protected.
  Older protection is cleared, not resurrected by removing newer roots.
  This is bounded
  second-use protection, not an unbounded frequency history or a
  guarantee of admission. Expiry, scope, pinning and physical fit
  remain authoritative. Auto is unchanged.
- Entries: `auto` or 0–8 complete checkpoints, not conversations.
  Positive explicit counts are upper bounds; physical admission may
  reduce them. Zero disables model retention; the original execution
  reserve remains. One history may use both a prompt checkpoint and a
  consumed-continuation checkpoint.
- Idle seconds: zero disables expiry (default). Positive values expire
  entries at the next cache lookup, insertion or physical-pressure pass,
  measured from insertion or successful restore. A cache with no further
  activity is not periodically swept. FIFO order does not change on a
  successful hit even when idle expiry is enabled.
- `--no-prefix-cache` disables listener sharing, not model-owned retention
  capacity. Model controls are applied on load/reload, not listener start
  or a document edit to an already loaded model. The actual cache bounds
  and policy appear in source-model admission diagnostics; idle pool bytes
  remain charged and reusable until physical retirement. Non-default
  enabling controls on an ineligible source route refuse rather than
  silently promise a cache.

Explicit native Reference64 RAM/SSD tiers retain the original model
and listener scope. Idle restore may prefer a compatible resident
or RAM checkpoint one canonical 64-token chunk behind an SSD root
at aligned8192..16320, based on measured original small-model cost.
A refused or stale RAM candidate keeps the original SSD fallback.
This is a bounded latency choice, not a new eviction policy or
general guarantee of lower latency. No live SSD transfer.
For idle placement with FIFO/LRU, the existing tier route can
move a checkpoint even at full logical capacity, excluding the
cold entries required for one upcoming full-context insertion.
The forecast reserves no physical backing or future quota, and
publication rechecks the exact surviving entry. Later requests
may still evict it. No live demotion or spill.
Idle demotion prefers entries without actual successful reuse,
then greater independently reusable backing, with cold order
breaking ties. Optional SSD spill selects the smallest sufficient
unrestored host image; an already reused RAM image is not spilled
only to satisfy the soft resident target. Ordinary FIFO/LRU
replacement and physical reclamation remain authoritative.

SDK servers opt in with `ServerBuilder::prefix_cache(true)` and an API
key. The older `prefix_sharing_scope(Some(key))` spelling remains an opt-in
but no longer shares the supplied key across listener generations or
with direct SDK requests. Explicit trusted SDK request scopes keep
their existing semantics. Scoped `TextService` ingress now carries
`PrefixRequestScope`; custom adapters must forward it into the original
scheduler (direct explicit keys convert with `.into()`). An unaware
service refuses scoped ingress rather than silently dropping the scope.
Do not synchronously join a listener from one of its own producers.

SDK original-source loads carry the same typed `PrefixRetention` in
`QwenServingProfile::prefix_retention`; use `Default::default()` for
existing Auto behavior. This is a cold load option, not a per-request
authorization or live policy mutation. The measured native HIP
direct-paged paths support the practical reference-aware pressure
mechanism. CUDA retains its independently qualified backing behavior.

### Source projection arithmetic

The cold model option `--projection-arithmetic auto|reference64` (YAML
`serve.projection_arithmetic`, SDK
`QwenServingProfile::projection_arithmetic`) is independent of listener
sharing and retention capacity. Use `ProjectionArithmetic::Auto` or
`Default::default()` for the existing stock/backend-selected behavior.

`reference64` explicitly retains the original 64-row projection
reference partition in the small original Qwen native ROCm cohort plan.
The initial serving scope is 0.8B/2B, eight active slots and eight
cohort slots, context >=16384 aligned to 128, direct paged128/R64 state.
Actual authenticated native projection and ordered FP32 provider
capabilities and resource admission are mandatory; incompatible
backend/model/geometry/capacity refuses, not a silent stock fallback.

~~~sh
zerogravity serve --offline --model local=qwen3.5-0.8b \
    --backend rocm --numerical native --active-per-worker 8 \
    --cohort-width 8 --max-context 18432 --max-output 128 \
    --projection-arithmetic reference64 --prefix-cache
~~~

The plan's `projection_reference_rows` appears in source-model
admission diagnostics and participates in its existing resident state
identity. This is a cold load option; reload to change it. Reference64
can change generated tokens compared with stock cohorts. It is not a
global deterministic-execution guarantee. The measured independent
complete-prefix and private-tail witnesses qualify the indicated
physical scope, not arbitrary mixed shapes or every backend.
On the qualified Reference64 route, the scheduler may share cold
prefix production at an exact common full-64-token frontier of at
least 1024 tokens, within the same original prepared model and trusted
scope. Model retention must be enabled. Already-admitted groups of
identical cold prompts preserve their own suffix producer. Other
pristine requests may wait on an earlier progressing producer and
request publication at their common frontier. The ordinary retained
cache owns this complete committed checkpoint, subject to its existing
admission, eviction and expiry bounds. Each suffix, final readout and
generation remains private. Later edits can restore the demanded
checkpoint while it remains retained; no arbitrary historical edit
hit is promised. Cancellation, missing or evicted publications, and
stalled producers release followers to their ordinary execution path,
without another wait. Existing fair decode/prefill scheduling and
admitted request owners remain in force. The scheduler's
cold_prefix_waits and cold_prefix_hits counters expose actual deferrals
and successful restores. No additional ingress wait or producer
registry. Auto arithmetic, disabled retention, unscoped and short
requests retain their existing execution. This is not a general
mixed-shape or all-context numerical equivalence guarantee.

On this qualified Reference64 route, a pristine miss against a
compatible retained history may also learn one earlier full-chunk
checkpoint. Retention is opportunistic: enough existing logical
entry and weight headroom must remain for the extra checkpoint and
ordinary prompt/continuation entries, and the original computation
must actually reach the checkpoint. The first historical edit may
still miss completely; later edits can restore the learned state
while retained. No additional cache or reservation is implied.

Consumed generated-history snapshots can have different arithmetic
history from a fresh prefill of the same tokens. The current measured
Reference64 contract does not establish decode-to-prefill numerical
equivalence; do not assume bit-identical fresh execution.

### Ordinary serving benchmarks

Benchmark the same public listener rather than a separate execution
binary. With the already running server above:

~~~sh
python3 -B tools/serve-bench.py --endpoint http://127.0.0.1:8000 \
    --model local --request-kind responses --prompt "Say hello." \
    --requests 4 --concurrency 2 --max-tokens 8 \
    --provider-snapshot-url http://127.0.0.1:8000/health
~~~

Run from the repository root. The endpoint is the server origin (without
/v1). The existing ZEROGRAVITY_API_KEY environment variable is used when
set; --api-key-env selects another variable. The default request kind
remains chat. Choose responses for stateless single-assistant text
SSE, or completions for an explicitly supplied raw
prompt. Chat and Responses use the selected model's template. The
benchmark does not render a model-family template for raw Completions.

Use --workload FILE for an open-loop schedule rather than repeated
closed-loop prompts. For example:

~~~json
{"schema":"zerogravity.serving.workload.v1","requests":[
  {"request_id":"a","prompt":"Say hello.","arrival_seconds":0,"tenant":"group-a","max_tokens":8},
  {"request_id":"b","prompt":"Name a color.","arrival_seconds":0,"tenant":"group-b","max_tokens":8}
]}
~~~

The JSON report records the actual request kind, offered/dispatched/
completed requests, failure classification, output digest, finish reason,
and actual reported input, output, total and cached-input usage (unknown
counts remain null). A successful length-limited terminal counts as a
finished transport request, also reported separately; it is not a complete
semantic answer. Responses validates sequence, selected model, item and
response identities, terminal output and usage. Unsupported outputs such as
reasoning/tool/media items do not masquerade as a supported text sample.

Latency and throughput are end-to-end client observations. TTFT measures
time to first nonempty text delta (offered time, including open-loop client
backlog; service TTFT is also retained). SSE chunk intervals are not
individual token intervals. The optional health snapshots preserve actual
effective scheduler config, catalog and counters; they are raw provider
observations, not independent physical proof. In ZeroGravity, scheduler
attempted/completed count execution steps; use registration
performance.completed_requests for completed model requests. Workload
tenant labels are not authenticated server tenants.

The existing --return-token-ids extension is available only for explicitly
enabled legacy Chat/Completions diagnostics; Responses refuses that option.
Absent individual token observations do not create token ITL or qualified
goodput. The paired tools/serve-compare.py accepts the same --request-kind
for both providers, including warmups, and preserves that kind in its
report and workload-matrix summaries. It does not imply the other provider
implements that route or that a measured ratio establishes source/math/
hardware equivalence. Compare exact output/usage/finish and verify source,
tokenizer and execution separately. See --help on each tool.

### Compatibility and diagnostics

The existing listener bounds HTTP/1.1 bodies, headers, connections,
multipart parts, frames, output and lifetimes. JSON/SSE and Realtime
project the original typed receipts. Ordinary objects contain no
ZeroGravity-specific required fields; unsupported requests receive an
OpenAI-shaped error with a safe message, stable code and parameter when
available. Accepted HTTP requests have server-generated correlation IDs.
Existing opt-in legacy token metrics retain their explicit correlation
and observation contract; do not enable these extensions for ordinary
SDK interoperability.

`/health` and native control diagnostics expose ZeroGravity observations.
Trusted authenticated HTTP/SSE diagnostics and per-request token metrics
are explicit opt-ins (see [CLI error diagnostics](CLI.md#error-diagnostics)).
Realtime events retain their standard safe shape even when HTTP diagnostic
details are enabled; safe error metadata still reaches the operational
observer. Diagnostic error responses and operational events do not leak raw prompts,
credentials or arbitrary failure causes by default.

Qualification is against installed OpenAI Python SDK 2.33.0 and the
specific tested native sources/adapters, not every OpenAI parameter or
all SDK versions. The [official Responses wire examples](https://developers.openai.com/api/reference/resources/responses/methods/create)
include the boolean `store` field even though that SDK's generated Response
class omits it; the actual store contract remains explicit. The legacy
Completions SDK's strict schema excludes null nonterminal finish reasons;
ordinary streaming client behavior is qualified with explicit event
assertions. General natural-speech accuracy,
trained embeddings, image/voice capabilities and optimized physical
performance remain separate acceptance work.
