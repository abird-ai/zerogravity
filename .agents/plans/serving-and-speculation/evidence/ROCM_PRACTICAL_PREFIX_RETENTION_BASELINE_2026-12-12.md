# 12 Dec — practical resident prefix retention, actual same-runtime HTTP comparison

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Runtime `a5874f1a3c54c4017979b8331efd4fd0d16b9801`, no inference source changes.
Exact release CLI on X2 SHA-256 `4fedb86693ccb1d2d7ce3810d2300f0c10fef85e2cc2b7f5f32af08b59653f55`.
Original BF16 snapshots 0.8B `d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c`,
2B `88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52`.
Full original manifest file lengths/digests and original tokenizer files verified;
shared tokenizer.json SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.

## Method

X2 gfx1151, native HIP V2, original BF16, context18432, active8/cohort8,
R64, page128/max-append64, device24GiB/host16GiB; actual admitted
geometry verified for each arm. Same model and listener policy across
each request population. Disabled means entries0/no listener sharing
(original18 roots). FIFO and LRU use8 entries/24 roots, expiry off.
Same physical budget, equal enabled physical envelope; disabled has
a smaller admitted state inventory, not eight unused retained roots.
Fresh serialized foreground listener per arm, original private-network
harness and owned lifecycle; distinct warmup cap8 not measured. Each
phase order disabled/FIFO/LRU (Long disabled/LRU); single pass, not repeated ABBA.
Exact raw original pre-rendered completion prompts and natural EOS,
temperature0/top_p1/n1; HTTP SSE token-ID observation on every arm.
First nonempty text TTFT and observed first token coincide in the
measured rows. Output rate is actual delivered completion tokens/
offered service window, includes prefill, decode and wire delivery.
Serial windows sum individual request wall times, exclude interposed
health polls and evidence writing. Post-first cost is median per-request
elapsed-minus-first-text divided by actual remaining output tokens,
not a claim about physical kernel ITL. No forced output or normalization
needed for exact matched populations.

Frozen input identities: Medium family `medium-shared-256-v1` in
`tmp/zg-refresh-20261211/numeric-medium/{2048-128,8192-128}.json`;
actual input counts2063/2046/2046/2040/2053/2049 and
8197/8180/8213/8251/8190. Long guard uses original engineering-v1
`tmp/zg-realistic-bench/selected-workloads/long.json`, first two
actual inputs16386/16344, cap256. Compare only byte-identical prompts
at their actual caps. All Medium arms: cold0..3, warm0..3, touch0,
new4, revisit0. 2K also has cold then warm eight-request identical
history5 wave (2049 input), each output cap128. Long: cold0, cold1,
warm0, warm1, no churn; disabled/LRU only. No new vLLM/SGLang arm.

## Repeated alternating histories (serial offers, active bound 8)

|Model|Workload|Policy|Requests|Actual output|Reused / input|Cold TTFT ms|Repeat TTFT ms|Repeat output tok/s|Repeat post-first ms/token|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|0.8B|2048:128|disabled|4|477|0/8195|599.79|598.59|62.81|10.94|
|0.8B|2048:128|fifo|4|477|8000/8195|603.83|28.18|89.93|10.96|
|0.8B|2048:128|lru|4|477|8000/8195|603.44|28.10|89.81|11.00|
|2B|2048:128|disabled|4|488|0/8195|1179.63|1186.87|31.88|21.75|
|2B|2048:128|fifo|4|488|8000/8195|1184.27|48.09|45.69|21.67|
|2B|2048:128|lru|4|488|8000/8195|1183.62|48.22|45.74|21.62|
|0.8B|8192:128|disabled|4|512|0/32841|2894.37|2960.39|27.65|13.08|
|0.8B|8192:128|fifo|4|512|32704/32841|2959.59|42.32|76.07|12.92|
|0.8B|8192:128|lru|4|512|32704/32841|2959.78|43.25|75.36|12.98|
|2B|8192:128|disabled|4|453|0/32841|5322.02|5310.00|14.17|23.86|
|2B|8192:128|fifo|4|453|32704/32841|5376.23|57.24|41.54|23.78|
|2B|8192:128|lru|4|453|32704/32841|5370.11|57.09|41.55|23.75|
|0.8B|16384:256|disabled|2|470|0/32730|7769.60|7745.87|20.68|15.44|
|0.8B|16384:256|lru|2|470|32704/32730|7882.18|55.64|64.44|15.35|
|2B|16384:256|disabled|2|256|0/32730|12444.71|12333.13|8.18|26.04|
|2B|16384:256|lru|2|256|32704/32730|12487.71|79.01|33.29|29.63|

## Churn and full serial population

|Model|Workload|Policy|Oldest revisit cached/input|Oldest TTFT ms|Whole serial actual output|Serial cached/input|Serial wall s|Serial output tok/s|
|---|---|---|---:|---:|---:|---:|---:|---:|
|0.8B|2048:128|disabled|0/2063|611.43|1268|0/22569|20.47|61.94|
|0.8B|2048:128|fifo|0/2063|619.19|1268|10048/22569|17.62|71.97|
|0.8B|2048:128|lru|2048/2063|24.83|1268|12096/22569|17.02|74.48|
|2B|2048:128|disabled|0/2063|1202.94|1312|0/22569|41.40|31.69|
|2B|2048:128|fifo|0/2063|1206.24|1312|10048/22569|35.70|36.75|
|2B|2048:128|lru|2048/2063|34.29|1312|12096/22569|34.50|38.03|
|0.8B|8192:128|disabled|0/8197|2944.84|1408|0/90266|50.53|27.86|
|0.8B|8192:128|fifo|0/8197|3059.51|1408|40896/90266|36.11|38.99|
|0.8B|8192:128|lru|8192/8197|37.30|1408|49088/90266|33.10|42.54|
|2B|8192:128|disabled|0/8197|5314.20|1172|0/90266|86.20|13.60|
|2B|8192:128|fifo|0/8197|5451.94|1172|40896/90266|60.28|19.44|
|2B|8192:128|lru|8192/8197|45.80|1172|49088/90266|54.81|21.38|

## Eight simultaneous identical prompts, 2048:128

|Model|Policy|Cold model steps|Cold TTFT ms|Cold output tok/s|Warm cached/input|Warm model steps|Warm TTFT ms|Warm output tok/s|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|0.8B|disabled|17408|2365.70|225.39|0/16392|17408|2453.25|219.96|
|0.8B|fifo|17408|2384.58|224.39|16384/16392|1024|113.68|476.88|
|0.8B|lru|17408|2387.85|224.82|16384/16392|1024|116.62|476.98|
|2B|disabled|17408|3629.85|142.54|0/16392|17408|3650.40|142.40|
|2B|fifo|17408|3701.93|140.86|16384/16392|1024|202.49|284.90|
|2B|lru|17408|3673.60|141.96|16384/16392|1024|201.26|283.46|

Both original models complete17,408 steps in every cold wave,
and1,024 steps in each enabled warm wave, for1024 actual output
tokens per wave. No in-flight shared-prefix producer coordination
yet. This measured redundant cold work is the next reuse target;
the eight-entry warm lookup gives useful results in this scope; its isolated cost is not measured.

## Actual post-group pool observations

Observed after producer-drain health checks, not sampled peak during
flight. Allocated backing includes idle reusable backing. Occupied
bytes count original occupied pages plus vector sets, not logical
snapshot-weight estimates or freed VRAM.

|Model|Workload|Policy|Admitted roots|State bound MiB|Max occupied MiB|Max allocated MiB|Max occupied pages|
|---|---|---|---:|---:|---:|---:|---:|
|0.8B|2048:128|disabled|18|4242.4|0.0|531.0|0|
|0.8B|2048:128|fifo|24|5656.5|289.5|817.5|1056|
|0.8B|2048:128|lru|24|5656.5|264.0|793.5|852|
|2B|2048:128|disabled|18|4242.4|0.0|531.0|0|
|2B|2048:128|fifo|24|5656.5|289.5|817.5|1056|
|2B|2048:128|lru|24|5656.5|264.0|793.5|852|
|0.8B|8192:128|disabled|18|4242.4|0.0|139.9|0|
|0.8B|8192:128|fifo|24|5656.5|651.0|790.9|3948|
|0.8B|8192:128|lru|24|5656.5|553.5|691.9|3168|
|2B|8192:128|disabled|18|4242.4|0.0|139.9|0|
|2B|8192:128|fifo|24|5656.5|649.5|787.9|3936|
|2B|8192:128|lru|24|5656.5|552.0|690.4|3156|
|0.8B|16384:256|disabled|18|4242.4|0.0|235.9|0|
|0.8B|16384:256|lru|24|5656.5|703.1|748.5|4680|
|2B|16384:256|disabled|18|4242.4|0.0|234.4|0|
|2B|16384:256|lru|24|5656.5|700.1|744.0|4656|

The 2B Long repeat post-first cost increases from26.04 to29.63ms/token;
the end-to-end rate still improves4.07x from prefill savings. Treat this
single-pass difference as a follow-up, not a general decode regression proof.

## Exactness and retirement

Completed 244 requests across 16 physically retired arms.
Matched enabled-control exact responses 160/160.
Every completed group's actual model-token counter equals uncached
input + actual generated work (natural EOS consumes the final model
token; length-limited output does not consume the last emitted token).
All recorded arms have accepted graceful lifecycle receipts, no
SIGKILL, and exact sampled idle VRAM272363520B, KFD0/busy0.
No new physical CUDA, 27B, Extended, cross-runtime cold A/B, actual
GPU Realtime, or cross-provider performance claim. Cold/disabled
comparisons here isolate this runtime's configured retention behavior,
not a proof of all kernel performance parity with the parked version.

## Reproduction and evidence

L5 authored run-local `tmp/zg-practical-retention-20261212/{build.sh,run.sh,private.sh,measure.py,report.py}`.
Same scripts copied and checked on X2; no new source overlay or inference
patch. `run.sh 620 2048-128 08,2b disabled,fifo,lru`,
`run.sh 590 8192-128 08,2b disabled,fifo,lru`; Long uses
`run.sh <bounded seconds> 16384-256 08,2b disabled,lru`.
Run one phase at a time with existing approved original sources.
Results/receipt hashes below anchor retained raw per-request IDs,
usage, counters, timing, source, policy and lifetime observations.
Raw X2 directories `tmp/zg-practical-retention-20261212/results/<profile>-<model>-<policy>`.
L5 gate recovery log in same parent directory. See owning serving
TODO for phase coverage, unresolved qualification and next design.

|Arm|results.json SHA-256|lifecycle receipt SHA-256|
|---|---|---|
|16384-256-08-disabled|0a36fa459885d4bca0c16fa5edb0fc445dde65565721e254a49273b1c73f8d38|fe315c71ad5b4fac08136de70100b06d17f1ea782548a309c15edc48ac76278d|
|16384-256-08-lru|27974636e15a139740820a0157a76e0c7d4f29c514b38040ebf85193bda7b404|f7eb8414ae870f5b71ef1434a486760e368e0bb17df7bb52d39a4458e7a5281d|
|16384-256-2b-disabled|a6f620c416fcffd0016f5f4ae79414de4baa2d0b1fb39bca5097152c943652c7|9d0b8baf1483fd1dbc556755517f23ed7eb790b8ad3838dea1c26dc2d9a82929|
|16384-256-2b-lru|9fd78e3628260e02c0f1babc8448fd07eefac5974449268020caa11955a3fb51|907b898bfbc2ac296b9491fcf4a033f6d9e67e4df5d6f170be01ebecf9b90448|
|2048-128-08-disabled|22f08b1b273694af06b27cbf3e0777c67b5aeeb6239ccf379e13fb4b6196e3e8|8ba3c8e228156e57f7ac449fc1bfb1f18931bb594c4c3fec26e577a04f007ee9|
|2048-128-08-fifo|be20fb817667609f33b69ee23c932b59e9b34aa8f676ed4faac105d75fbe0eda|56d46da7048fe2e5d90e37099bc702489754ecd31b1f4858c8d4fe12777e6990|
|2048-128-08-lru|38f18ba66f44a72d590e089a5a37a03a751983ea4e286e3db54e3c066c4162af|bb9c41d50d7b3fc77a59ce6950142f8271d353157802deb64b77b61af9083510|
|2048-128-2b-disabled|0388ec80fce64b74ddd3b4880439b2d4c865ad7b477d19b7a8e58a1591f5d5a1|bb7d253e0e4b16a57f7f939d9404c3e2e4b07b02a9c01209a7dd813e54f8e345|
|2048-128-2b-fifo|e3e1eb07723e281316992c39c2b3ee902847df44804ad4e3972ccbaec5c63b1a|5b4c1272a0b0fbfb7fdcc0556f18f0e37cb1ba328d618ace79c4aea60a4605fa|
|2048-128-2b-lru|dbc28749f1aeee83db74d1c1af703b27e8552263f032434df4ca09faee926fb5|d51d2b129937b301576b2cb6af99c9cf89972467f6e59263056e3737f03d3a0b|
|8192-128-08-disabled|3c57ffa496eddbc9a88a0ffa2845d85ddff3474534d8d77daf339784e46a8d63|607fdda5a7f4ca8513063e6baa3e33d7a58bb7ec7e878215a27e6359ccd8924e|
|8192-128-08-fifo|a43d11235905c476954574d44936307b2c72defed4c711b08f3312a2851c3268|451f68fcc99fdb28dfdcd9565952eecfc808606449c4ebbe2135d0372c49badc|
|8192-128-08-lru|1efead60488d5e8586e0d02f8d8a18b3c24298488e3fcd3353a4b47834d23633|9d5dd1193526610e9c6ce44059adf066e3594e8a3a0b5f6f76513365778f2345|
|8192-128-2b-disabled|e18d5bf09d6fcc3bb6eb0fbc632aeb2acf2707d8d286963e7d36c9f5e7f08400|115fcf731df4845d87b8ff37cbadfaf9ad7e10dd7147b60dc352891856575fd2|
|8192-128-2b-fifo|1dc2f57764bd1cafbe1a07f56d547041ec03d7340d69255f29087c6ca1ed53a7|ac0090d57ee82d531b98b0dc1469950842d10a97d7540d4068c3fc4daeadda9a|
|8192-128-2b-lru|76ea1a1ccfbe537835ff55877b9be7cab8e24f51d664c8207bc904d16e7a5ea3|be799c051bc67c51ab3d306978f9763f836df58232c09694d3fc16d0e0a6455d|

## Workspace gate

11/13 phases covered on unchanged runtime (source prior; gpu, cpu, sdk, cache, references, cpu-product, serving, native-protocol, native-ui, acquisition recovered). Remaining: portable-release, tooling. CUDA-only serving/acquisition compile and minimal serving CLI tests recovered before GPU phase. L5 scratch gate-recovery logs preserve phase boundaries; first recovery hit its 1500s deadline in native-ui after native-protocol passed. Resumed only outstanding phases. Prior default strict CLI Clippy passed. No new Rust source.

Second bounded recovery completed native-ui and acquisition, then reached its
200s deadline compiling portable-release. Portable-release and tooling remain
unqualified on this exact runtime. No reported failed test in either attempt.
