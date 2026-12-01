# Local Web control UI

SolidJS / Vite, no Node runtime in the product. The optional Rust CLI
feature **web** embeds exactly the committed production assets in
dist/; the default product includes this feature. The native and Web
clients share the same foreground runtime and active configuration
selection and one host-owned action slot. Home / Running / Serve support
explicit resident load, invoke, load-and-run, unload, and inference start/
stop. Models / Downloads / Devices also expose original cache, acquisition
and physical-device owners. Profiles / Config / Logs use the shared
configuration owner and bounded foreground operational observations.

Run **zerogravity web** (or **zerogravity --profile NAME --offline web**).
The default is `127.0.0.1:8080`; `--listen :0` requests a free loopback port.
To listen on every IPv4 interface, use `--listen 0.0.0.0` (port 8080) or
`--listen 0.0.0.0:0` (OS-assigned port). For remote access, replace the
loopback IP in the printed private URL with the server's numeric IP. Keep the
port and control fragment. Use plain HTTP only on trusted networks or via a tunnel.
The native TUI Home/Serve **b** action exposes the same-process private
URL without launching a second runtime. Closing a browser tab does not
retire its host. Ctrl-C/SIGTERM or confirmed native process quit joins
the Web connections, cancel/join the shared action worker, then retire
inference transport and runtime.

## Explicit native attachment

With Linux and the `web,native` features, run:

    zerogravity web --connect /absolute/private/host.sock

The existing native host supplies fixed grants and configuration. Attachment
does not read the client's local config/cache or accept local --config, --profile
or --offline options. An unavailable, incompatible or replaced host is an error;
there is no automatic fallback or mutation retry.

This bounded consumer supports live loaded-model status/performance, configured
or cached-selector load, load-and-run, invocation, exact-model unload and
allowlisted settings in the host's fixed document. Leave the source blank for the
configured routes, or type a cached selector, optionally `ID=MODEL`. Loading uses
the host's fixed cache and run/serve policy; it never downloads missing weights.
Load-and-run requires exactly one configured route. Backend/device overrides are
unavailable in this attached consumer.

Load needs observe and manage_models, plus an advertised configured-load capability
with fixed host configuration/cache context. Load-and-run additionally checks run
and private_details before loading. Native run output needs run and private_details;
unload needs manage_models; settings need manage_settings, private_details and a
host configuration context. Models also lists the host's cached snapshots when
observe and maintain_cache are granted with a fixed cache context. It keeps one
32-row page with Next/First controls; select a snapshot to load its exact digest.
Listing is metadata only, with private source labels filtered and no payload
verification. Devices displays the host's read-only physical observations with
unknown values preserved. Neither view reads the browser process's local cache
or device inventory.

When the host advertises the corresponding maintenance commands, Models also
supports Inspect, Verify payloads, Create alias, and Preview/Remove snapshot.
Removal requires explicit confirmation and rechecks active readers and canonical
references when applied. A preview grants no reservation. Busy/referenced removal
is refused; incomplete removal reports partial work rather than success. Aliases
are never silently retargeted. These actions use the original host cache and
retained operations, including across browser disconnect and Web reconnect.

With observe/manage_sources and a fixed host configuration, Discover lists the
host's source names and model catalog independently of cache access. Local folders
show metadata from preconfigured roots, with all paths kept private. Browse
recommendations uses the host's curated entries. Search online is a separate
explicit action and requires the host's online_sources grant and provider support.
Neither selection nor refresh performs a network search or downloads weights.

Browse pages preserve the exact source, query and pagination through retained
native operations. Payload holds and catalog support remain visible; metadata
does not grant acquisition or loading.

Browse files or Inspect repository explicitly reads remote repository metadata when
observe/manage_sources/online_sources/private_details and host support are present.
The read-only table shows the resolved immutable source, relative filenames, roles,
exact byte counts or Unknown, and original payload holds. Provider repository URLs
and hf:/gh: locators may select a branch or commit; local paths and object URLs are
refused. No file selection, download or load occurs. Oversized complete observations
are refused, and ordinary cold/status refreshes preserve the pending inspection
and its pinned result. Lost receipts and reconnect never repeat the request.

Manage sources additionally requires the host's private_details grant and supported
native source management. Add or edit Hugging Face/GitHub definitions, or enable,
disable and remove existing sources; changes stay in the editor until Save changes.
Local directory roots remain private and can only be configured from the native
client or CLI. Removing a source never deletes its files or cached models.

Saving uses the original observed host document. An intervening edit, expired
observation or lost outcome leaves the draft visible and refuses automatic rebasing
or retry. Refresh sources explicitly replaces the draft with a new host observation.
Ordinary inventory/status updates do not discard the editor.

Relevant cache/model/source/settings owner changes and observation gaps refresh
the cold shelf; token activity does not scan it or clear a pending browse.
The host remains the policy authority for its profiles, partials, listeners and
acquisitions. Device placement is not granted by inventory access.

In **Models → Acquire on host**, choose exact files, an approved catalog target,
or **GGUF filename tag** if advertised by the host. Supply the tag explicitly
(e.g. `Q4_K_M`); an optional subfolder narrows the match. Online preview shows
the pinned revision and selected files, including companions when reported.
Review and confirm before transferring anything. Editing the tag invalidates
the old preview and confirmation; no action loads or runs the model.

Closing the browser leaves its process-owned action running. Closing the Web
process releases observers and its foreground run receipt; accepted management
work and the original Service remain with the native host. A foreground cancel
requests cancellation without claiming a terminal that was not observed.
On Linux with native support, bare `zerogravity web` attaches to the default
Service if present, otherwise it creates one. `--embedded` always creates a
separate owner.

## Browser control boundary

The random 256-bit control credential is transferred in the URL fragment,
removed from the visible URL, and held in tab-scoped session storage until
lock/tab close. It is independent of the OpenAI inference key. On every bind,
Host must match the accepted connection's numeric destination, not the wildcard
or a forwarded header. Owner data requires the bearer and same-origin checks;
public static assets contain no credentials. POST also requires the exact
Origin and application/json.

The wire accepts only typed actions: POST /zg/control/actions admits one
explicit action and returns a decimal string identity. GET
/zg/control/actions/ID observes the exact active or latest retained Web
receipt, including a bounded generated-text prefix and original final
usage. SSE /zg/events invalidates owner/action observations. No action
queue or automatic retry on ambiguous acceptance. Cancellation targets
an exact active Web identity; native private action results never appear
on the Web. Browser closure/lock does not cancel the process-owned action.
All source/admission/lifecycle decisions use the original resident owner.
Browser model input accepts cached selectors or blank for the trusted
selected document, not arbitrary local paths or remote URLs; acquisition
is never implicit. Unload and stop require explicit confirmation and the
observed registration or generation. The inference key is host-configured
and never accepted or exposed by the control API.

Authenticated GET /zg/control/inventory/models and /devices are cold
owner observations, not execution/admission leases. Relevant cache
mutation and terminal download events invalidate model inventory;
load/unload events invalidate device observations. Resync and explicit
refresh reread the visible shelf. Progress and token events do not scan
the cache.

Cached snapshots support exact-digest inspect, verify, load, load-and-run,
load for serving, additive aliases and preview/confirmed removal. The
original cache decides busy/referenced/incomplete/durable outcomes.
Listing is metadata only; a partial checkpoint key cannot authorize a
transfer. Repeat the exact pinned acquisition intent to revalidate a
partial. Explicit acquisition uses hf:/gh:OWNER/REPO@FULL_COMMIT plus
exact relative filenames or quant:NAME, or an approved catalog recipe.
Preview is non-mutating; actual pull requires confirmation and respects
offline and original admission/publication policy. No automatic download,
quota increase, eviction or implicit load. Direct exact-operation
pause/resume/cancel addresses the original transfer, even while the
shared worker owns the pull. The operation ID is distinct from an action
receipt ID. Device selection requires an exact observed physical ID and
cached digest for a policy check or explicit load, not a persistent
configuration change or implicit fallback.

Authenticated GET /zg/control/inventory/profiles and /config/NAME (or
/config/@active) expose the original profile list and a bounded typed
configuration observation. A browser retains only the latest exact observed
ConfigFile snapshot through an opaque token; another document observation
can require a refresh, and changed bytes refuse a stale draft. Typed
create/copy/validate/activate/set/unset/replace/confirmed removal use the
same action slot and atomic file owner as the native editor. Default,
portable and currently active documents cannot be removed. Activation
changes only future actions. The browser can edit safe scalar/physical
selector policy fields, not arbitrary paths, model graphs, prompts or
credentials. Raw YAML view and replacement are limited to wholly safe,
validated documents, normalized without comments; unrestricted raw repair
is native-only. An existing trusted document can be copied or activated
without disclosing its protected contents. No selected-profile pointer is
persisted.

Attached Web cannot activate or replace a host profile. In a stored named
profile, **Run once with profile** opens a draft for a chosen ready registration.
It uses only the displayed chat/raw mode and output-token limit; supply the
prompt yourself. Send revalidates the original document, then uses the existing
foreground run. Cancel, a stale draft or a refused limit cannot start inference.
Other prompts, loads, listeners and the host's selected configuration are unchanged.

GET /zg/control/inventory/logs exposes one bounded 128-entry operational
ring per foreground host (native or Web standalone). Action and owner
outcomes have safe correlations, not model text, prompts, filesystem paths
or credentials. Search/level/component and pause/follow are view-local;
collection continues, old rows can expire, and there is no durable log.
SSE configuration/logs invalidations refresh only relevant visible shelves.
A refused cold read may be retried finitely; mutations are never retried
implicitly.

## Development / reproducible build

From this directory:

    npm ci --offline --no-audit --no-fund
    npm run test
    npm run build

Use the checked-in lockfile and already cached dependencies; do not update
versions implicitly. Review/commit source and generated dist/ together.

After building the Rust CLI, run the real Firefox smoke:

    node src/browser-smoke.mjs PATH_TO_CLI

Use installed Firefox in a private loopback network namespace. The existing
cached model release regression can additionally exercise actual browser
model/cache/device actions and load/run/serve/unload with ZG_TEST_BROWSER=1
and the original approved fixture (no download). The existing ignored
pull monitor child can also exercise live transfer buttons in Firefox:

    node src/browser-smoke.mjs PATH_TO_COMBINED_TEST_BINARY --download-fixture

The child uses a deterministic protected transfer, not a remote provider
or live-cache mutation. For actual simultaneous TUI and attached Firefox
pause/resume and cancellation, use the same combined test binary:

    python3 -B ../tests/fixtures/tui_shell.py PATH_TO_COMBINED_TEST_BINARY --shared-download-fixture

The private launch capability is passed to the owned browser fixture over
stdin; both clients observe the original transfer and native quit joins
the host. The usual Rust gate runs embedded HTTP and native terminal
fixtures without requiring Node or Firefox.

The bundled third-party notice is served at /ui/licenses.txt.
