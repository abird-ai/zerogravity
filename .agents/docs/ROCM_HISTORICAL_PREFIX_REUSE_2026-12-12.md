# Historical prefix adaptation — 12 Dec

Tested parent f5f51439; exact overlay
addfacb3f5699d2c0f57e1e2bfc814f01a3a017f6afdb0f7d2cf8376574aa3f2,
X2 release CLI 8b1edf8d52dc4fdcd8aa82c954abd565df4287b8521088e51bb22c0d0920c466.
Original BF16 0.8B/2B native HIP Reference64, R64/paged128, context18432,
active/cohort8,24GiB device/16GiB host; original approved tokenizer.
Final parent advanced independently via74705206/84a22f35 (CI/Nix/release
inputs); crates/Cargo files and owning plan unchanged. Full gate measured
before those commits, not claimed fresh for their assembled revision.

## Selected policy

After an authorized pristine miss, inspect exact common token length among
compatible retained entries. Semantic hint only, no hit, recency change or
payload reader. Actually admitted Reference64 geometry only; at most one
earlier full64 target>=1024, below ordinary last-prompt frontier.
Original request carries scalar target, publishes only at actual committed
frontier via optional original snapshot retention. Check spare logical
headroom for three entries and target+2*context weights both at lookup
and publication; observation, not future/physical reservation. Skip
duplicate target or insufficient capacity; no eviction solely for learning.
Ordinary cadence, live demanded frontiers, physical admission, scope,
expiry and eviction unchanged. Late hit clears hint. Partial hits do not
learn yet. No extra owner, queue, index or stock arithmetic change.

## Measured qualification

Engine147/147, all13 workspace phases on exact tested overlay; both
models original physical cancellation/one-entry pressure/listener stop
pass (four physical arms). Previous production f5f51439 controls,
same explicit arithmetic, fresh lifetimes, frozen prior edited
8K/Long prompts, natural EOS. Seven serial requests: original cold/warm,
first edit, later distinct edit, both repeats, original revisit.
8K LRU8 and tight4, Long LRU8 actual16386/16402/16401 cap256.
42/42 adaptive/tight comparisons exact; fixed comparator14/14 exact.
84 requests/12 arms, including controls.

|Model|Profile|Later edit TTFT ms old -> adaptive|Steps old -> adaptive|Output tok/s old -> adaptive|
|---|---|---:|---:|---:|
|0.8B|8192:128|2883.0 -> 479.3|8293 -> 1253|28.28 -> 60.63|
|2B|8192:128|5314.8 -> 806.6|8293 -> 1253|15.24 -> 32.95|
|0.8B|16384:256|7821.0 -> 1609.4|16602 -> 2586|18.40 -> 42.43|
|2B|16384:256|12686.2 -> 2351.2|16527 -> 2511|7.89 -> 22.41|

First edit remains cold, learns7040 or14016 only when computed.
8K first edit entries6->7, occupied pages2364 unchanged; later
entries8->8, pages3156->2484. Long first edit pages4668->4680 and
4644->4656; later6228->4932 and6204->4908. Post-drain, not peak/freed
VRAM. Warm repeats exact and same work. Tight4 skips, later edit
cold, original revisit evicted normally.

## Fixed sparse comparator (diagnostic only)

Same headroom/geometry, one aligned 75%-of-prior checkpoint on each
cold miss. Overlay559cc6733746e3ad6f35249d136b5bdc28ec67d18c3679374cf31bdd542e3395,
CLI177c072dd0088420c4ecadabd9566ea4c43ea7851e4f738417fa31de2a8a1a32.
Not selected. Both models first/later restore6080/6080, adaptive0/7040.
Fixed saves12160 vs7040 steps in edit-rich sequence, wins total work.
Before edits fixed6/8 slots vs adaptive4/8; pages1596 vs1572.
After later edit fixed2028 pages vs adaptive2484. Fixed first/later
TTFT853/853ms and1443/1456ms vs adaptive2836/479 and5291/807ms.
All14 exact. Adaptive conservative default preserves independent-history
slots before actual demand; fixed measured alternative for future policy.
No claim of universal superiority or measured unrelated-session matrix.

## Generated-history numerical discrepancy — OPEN

Actual emitted first-turn128 IDs decoded by original tokenizer;
text SHA256 verified against delivered text. Render original+assistant
answer and two distinct followups, plus an interior assistant-word
edit. Identical rendered input hashes and first output enabled/disabled.
Original8177+127 consumed=8304, two followups8330 restore8304,
assistant edit common8239/8241 but restores8128, repeat8320.
Raw rendered multi-turn completion, not separate chat endpoint test.
20 requests/four arms; 7/10 enabled-vs-disabled outputs exact.
0.8B next-turn first differing emitted index9 and sibling index0;
2B next-turn index46 (zero-based). Input/output lengths, finish,
prompt hashes agree. These hits use existing consumed-history
retention, not learned misses, but previous-runtime attribution
UNVERIFIED. Attempted f5f51439 comparison refused by idle guard
(exit75, another GPU owner); no arm launched. Next rerun previous
binary safely and compare complete consumed-generation vs full
prefill replay roots/logits at matched frontier; qualify arithmetic
or aligned fallback/provenance before widening generated-history
and partial-hit cadence. No exactness claim for these three responses.

## Evidence and outstanding

Scratch tmp/zg-historical-prefix-20261212 on L5/X2: candidate.patch,
build.sh/http.sh, measure.py/measure.sh/private.sh, report.py,
sparse.patch/sparse-build.sh/sparse.py/sparse.sh, turns.py/turn-measure.py/
turn-measure.sh. X2 build.log,medium08.log,medium2b.log,long08.log,
long2b.log,sparse.log,turns.log,turn-control.log,results/,turn-results/.
qualification.py awaits previous-runtime control; initial cold-equivalence
assertion rejected. L5 final-gate.log all13 tested phases. 104
requests/16 completed HTTP lifetimes, all retired272351232B, plus
four original physical lifetimes. No owned jobs running. Final X2
another owner KFD1/busy92, no interruption or active checkout change.
L5 signed checkpoint, bundle prepared for later safe sync. No push.
Independent provider/27B/Extended/full Long/archive work remains;
kernel and advanced tiers parked.
