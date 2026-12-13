# Historical prefix adaptation — 12 Dec

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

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
Initial historical28/28 adaptive and14/14 tight output comparisons
exact; fixed comparator14/14 exact.84 requests/12 initial arms,
including controls. Additional matched-capacity, unrelated-history
and generated-history controls completed during recovery (below).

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
No claim of universal superiority.

Recovery added matched prior4-entry controls on both models. All14
responses, cached usage, executed work, entry counts and occupied
pages exactly match adaptive tight4 in each group; original revisit
misses in both. No demonstrated eviction change from learning.

Fresh0.8B four unrelated 8K histories, cold/warm x4, touch oldest,
new fifth, oldest revisit: adaptive and sparse each11/11 exact vs
prior, same cached usage and executed work. Adaptive preserves every
entry and occupied-page count; sparse temporarily adds two entries
(4->6,6->8) and12 pages after first two cold histories, then eviction
recovers identical warm hits. No observed extra miss. Adaptive
demand-only selection is conservative, not a claim of faster
execution in every population.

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
prompt hashes agree. These hits use existing consumed-history retention, not learned
misses. Initial previous-runtime comparison refused by idle guard
(exit75, another GPU owner). Recovery reran f5f51439 safely:
new enabled vs previous enabled10/10 exact, including cached usage,
rendered input hashes and emitted IDs; previous enabled vs fresh
disabled has exactly the same three mismatches and first differing
indices. The discrepancy is inherited, not an adaptation regression.
Assistant edit8128 restore and repeat8320 exact against disabled
on both models. No new generated-history optimization selected.
Next compare complete consumed-generation vs full prefill replay
roots/logits at matched frontier, actual emitted token history.
Reference64 prefill-chunk equivalence does not prove decode-origin
replay. Isolate the first arithmetic divergence and qualify exact
continuation or conservative compatibility/fallback before widening
generated-history or partial-hit cadence. Do not assert the cause
until the physical witness, or silently redefine numerical acceptance.

## Evidence and outstanding

Scratch tmp/zg-historical-prefix-20261212 on L5/X2: candidate.patch,
build.sh/http.sh, measure.py/measure.sh/private.sh, report.py,
sparse.patch/sparse-build.sh/sparse.py/sparse.sh, turns.py/turn-measure.py/
turn-measure.sh. X2 build.log,medium08.log,medium2b.log,long08.log,
long2b.log,sparse.log,turns.log,turn-control.log,results/,turn-results/.
Recovery scripts capacity.py/capacity.sh/capacity-private.sh,
tight-control.py/tight-control.sh/tight-control-private.sh,
recover-report.py; X2 capacity.log/tight-control.log/turn-control.log,
capacity-results/,tight-control-results/,turn-results/.
Initial cold-equivalence assertion correctly rejected. L5
final-gate.log all13 tested phases. Recovered aggregate
recovery-summary.json SHA256
327826b51dfd2cbcc8bc43257b20bf9b7b71bd0bd7b0512356b7b66a1f012130.

Final88/88 exact matched previous/policy-control comparisons:
adaptive28, matched tight14, fixed sparse14, independent capacity22,
generated previous enabled10. Separate generated fresh7/10, same
three inherited mismatches.161 measured requests/23 HTTP lifetimes
(including controls, excluding distinct warmups), all actual work
counters match; all graceful terminal receipts/no SIGKILL, all
retire sampled272351232B; plus four original physical lifetimes.
Recovered X2 idle0/KFD0, no interference with other owner's job.
Implementation signed2824a615, exact tested two files verified.
Other agent's build commits retained. No push.
Independent provider/27B/Extended/full Long/archive work remains;
kernel and advanced tiers parked.

## Recovered evidence inventory

| Arm | Requests | Result SHA256 | Lifecycle receipt SHA256 |
|---|---:|---|---|
| results/16384-256-08-control | 7 | `17e951f703bce90d9397a7e978a6149f0b40f5928351ff3223eaf0ade212a710` | `329ab3cd604a583f08abca43366a0c51b2219984e2630b7e81fceda9c6286f2a` |
| results/16384-256-08-reference64 | 7 | `6090adbc94b4b878344ecf13376d13af0a6fa237c79208a9275479b7976b603b` | `9a29efb567a6ddbd330a0708cc30d174257c8019d3bc1e935e86bb498e005005` |
| results/16384-256-2b-control | 7 | `e9f80e7cc8c46491119311ae7209cc89c75cec3d74f42ca3ea63f589a3fb23ca` | `797ce24c3e7686444a0995c3cfa4e9007d860762a33ec0dd8e20e70ae6063d45` |
| results/16384-256-2b-reference64 | 7 | `c49c5ddfb7dbd22ec0fd7ad2bbd29ad8555bf75d0e91dfb94b7861c42a46ce34` | `645c34fd86bf12cf2e5f93fe3a27d65407878992794022bb6b059a906664861f` |
| results/8192-128-08-control | 7 | `cec9ac83a369dfec8b9d428a8abf688ae3aee17d174e32df55cc2a381e92d493` | `ab8aa01295b5038707deb661343765f313891989bc5901040624a3bd097effb4` |
| results/8192-128-08-reference64 | 7 | `b12033d699e3dc3376c26819afcbe362457281586cff80f55718c11888cc1275` | `b559f2201f61730af01b5e9e5b18e34e2e3a46bf513bda5a7ffbde88dc5ea780` |
| results/8192-128-08-sparse | 7 | `c401b9d10afa0b30321a1f5d4beb4e992633a6d3528868eb8c46e73b4b67fa41` | `36fec4c059cfa63030ed0a35f07db29a83d3f862bb123d8b72ed8c1f8afbbb9f` |
| results/8192-128-08-tight | 7 | `ac42aaa2a0ff90d521b19e996b0954cd0142a063c577e046448111cd602f4d6d` | `99d5ed706a26784d869dafd7f577c5439dc3f0b483e5417b6e5402cfda2e3797` |
| results/8192-128-2b-control | 7 | `70e862c3eacf261d94ba1c15eb2d413e18d5e0d907c7065f4d71cbe0584fe15a` | `7d890aa3d754b2278c2f02dbe780577512524a22c5b729d8adc31a4248d60921` |
| results/8192-128-2b-reference64 | 7 | `072f78c94c99818dccccb598f8d3393cf6e61815b171ffa8e9e4c532e2ff5933` | `c5c9d833957ccdf6bd087bf14bc308b8127051188e07d89f329d594e49b0ea45` |
| results/8192-128-2b-sparse | 7 | `0f1040a6d53767c9f0b415b343ebd7d6173f5a9ea0ef1059fada5f9f3ae7a875` | `1b2272555d4eb89289dde06599d042f19c5ddd4884b6a6c3be8f0f7ca0d82d06` |
| results/8192-128-2b-tight | 7 | `5f81ea3404f66fdb5a0798fdcf8d150d472ddefb78c486c377d8463c758d5b21` | `8a6aec9cfa1e3ec46090aba3b9a5ab6569773836f390ff141fd0b668e1c35471` |
| tight-control-results/8192-128-08-control-tight | 7 | `414cb7717fda5d56f762fb282dbcf23aab4c75672e09c3b251d03ad03ddd67a7` | `74ae535ef3ee76b9c40f26fc4eba07519ccacac7fa1ab00cab9f009cbe991c82` |
| tight-control-results/8192-128-2b-control-tight | 7 | `b910f01102a5e9884d839ff6164cbafd45fe674994511b86f9cbf00c6a4bee1f` | `0cc01d60d80436353e208f94230b25a7003b9af53d0df01b018456d86a3f24d2` |
| turn-results/8192-128-08-control | 5 | `d924bd14ace98942ed46a6be6b76d8c9cfec72594fcbec932119dec2173708f9` | `e4338fc67298888b739915fd17836f46899441702c4f153156d25b305d878e2d` |
| turn-results/8192-128-08-disabled | 5 | `64f3fa0c60b693c5557b791dd46700cd063b7ce6b9b7bb9ac5216476edb7a8e8` | `9bb542e895dade453685ccbe987612b6524c3d16670c62a53736986656b2a685` |
| turn-results/8192-128-08-reference64 | 5 | `b936ca78751f3862b44093ad63f5b126f5ae4c38eb23fca5e13f59a8c103838b` | `a058fbe7c9a74e4db60ecf90993fb6d56096883ff3a20094ef7b34b25aed2b4e` |
| turn-results/8192-128-2b-control | 5 | `d1393ca566a4961af7079297621e6f740847d9cb2a2babfea06e075939a83ad2` | `fb2a4a620cfca742bbd9003b859f682a873b32fcb3d7dfa4faeff978bf7e7f25` |
| turn-results/8192-128-2b-disabled | 5 | `a8651ee6cb89bdbeed06a3cfd657edc2bd3105c95028407fc98c5e8f38229e78` | `fa712446455acb25484c626237a4a5edbce003813ea734616c1fa55d6dae48b8` |
| turn-results/8192-128-2b-reference64 | 5 | `bb9d2f2850cb331a1ae366711ad5187509d6b564f961787d5cd34e04afd3944a` | `182aa4aca41cff25ef6ccea292cc3a245147369559cb7530947c08ffd3d6c1bd` |
| capacity-results/8192-128-08-control | 11 | `ebe0dc2a25cb9b5f81dace8621ee308dd2296bd9f0bee95f8a5d164825d72918` | `9301605348494821dd150a253035bc4716c82f5361c48ee14480bdfce579902f` |
| capacity-results/8192-128-08-reference64 | 11 | `4f5ee563af5c07276d56e685ef1d0bbfefb1e4950d8bd41810d2312508ad90ff` | `c3b1faa0fdfc09c86b5d3e6285baa293a7cd58e6bf754bd4a5438d007e7891ac` |
| capacity-results/8192-128-08-sparse | 11 | `d7eb5e6d8918ae83c72ab00c03a6291f399b7d0d57f4895347115941d9a6f73d` | `65752188cfee58437d9753803dc8f3d8456f86fdd6cdc5ee188b08a0769f8d8a` |
