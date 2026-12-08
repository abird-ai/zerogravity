# Technical review packet

# Zerogravity
## A composable execution architecture for AI models, heterogeneous accelerators, and distributed state

**Technical whitepaper · Design proposal · Version 0.1 · 12 October 2026**

**Status:** proposed architecture, not a report of an implemented or experimentally validated runtime. The concrete engineering contracts are specified in the accompanying [Engineering Specification](ENGINEERING_SPECIFICATION.md). The source-linked bibliography is in [References](REFERENCES.md).

---

## Abstract

AI execution systems increasingly optimize different layers of the same problem: model operator semantics, low-bit arithmetic, memory residency, batching, compilation, accelerator placement, state reuse, distributed processing and user-facing serving. Many optimizations are valuable only for particular model architectures, shapes, hardware or request regimes. Combining them often requires parallel serving engines, duplicated state managers, incompatible device runtimes or model-specific integrations. Generality, meanwhile, can impose unnecessary dispatch, conversion and synchronization costs.

**Zerogravity proposes a single Rust-owned, composition-oriented AI execution architecture** that separates mathematical semantics, task control, physical implementation, resource residency and session state. An immutable SemanticProgram expresses model computations and versioned effects; a compiled ExecutableBundle contains closed-region implementations and asynchronous resource commands. One RegionExecutionProvider boundary accommodates direct kernels, captured graphs, ahead-of-time accelerator graphs and statically scheduled fabric programs. A small TaskDriver controls different AI tasks without imposing an autoregressive token loop on encoders, speech, diffusion or future training extensions. A per-session coordinator publishes one consistent logical StateRoot only after every required state domain and physical event is prepared. A resource authority admits model, task and device memory under real physical budgets, while fast device-local pools avoid a central per-kernel allocation bottleneck.

The same execution spine also supports independently placed compute, model parameters, mutable session state and immutable caches across local or authenticated remote machines. Built-in multi-model routing separates model identity from warm physical replicas, enabling one-command local use and a versioned OpenAI-compatible API subset without another inference engine.

The proposal targets a measurable Pareto frontier of **semantic fidelity, latency, throughput, memory efficiency, energy, developer effort and composability**. It does **not** claim unprecedented performance, universal model support or functional accelerator backends today. We present the architecture, invariants, trade-offs, falsifiable hypotheses and staged validation needed to determine whether it can deliver those goals.

**Keywords:** AI inference; semantic compilation; model serving; operator specialization; heterogeneous accelerators; asynchronous execution; KV and recurrent state; distributed placement; model routing; Rust.

---

## Contents

- [1. Introduction: why a unified execution system?](#1-introduction-why-a-unified-execution-system)
- [2. Architecture principles](#2-architecture-principles)
- [3. The minimal execution spine](#3-the-minimal-execution-spine)
- [4. AI tasks as distinct control policies over one executor](#4-ai-tasks-as-distinct-control-policies-over-one-executor)
- [5. State consistency is a primary execution contract](#5-state-consistency-is-a-primary-execution-contract)
- [6. Resource ownership and efficient execution](#6-resource-ownership-and-efficient-execution)
- [7. Hardware universality without pretending devices are equivalent](#7-hardware-universality-without-pretending-devices-are-equivalent)
- [8. Distributed execution: place computation, parameters, state and caches independently](#8-distributed-execution-place-computation-parameters-state-and-caches-independently)
- [9. Built-in multi-model service and local UX](#9-built-in-multi-model-service-and-local-ux)
- [10. Quality and security model](#10-quality-and-security-model)
- [11. A falsifiable evaluation program](#11-a-falsifiable-evaluation-program)
- [12. Implementation and evolution strategy](#12-implementation-and-evolution-strategy)
- [13. Limitations and open engineering questions](#13-limitations-and-open-engineering-questions)
- [14. Conclusion](#14-conclusion)
- [References and reproducibility](#references-and-reproducibility)

---

## 1. Introduction: why a unified execution system?

A contemporary AI model may contain dense projections, multiple attention varieties, conditional experts, learned state compression, recurrent matrices, audio/vision encoders and external lookup structures. Its request may require millions of relatively regular prefill operations followed by many latency-sensitive incremental steps. Another model may execute an encoder pass, diffusion iteration or vocoder stage instead of autoregressive text generation.

Hardware diversity makes the challenge harder. A consumer APU shares physical RAM between CPU and GPU; a discrete accelerator has its own memory and expensive interconnect; a rack of GPUs coordinates collectives; a TPU-like or wafer-scale system compiles much larger regions into device-owned programs. A second machine might offer capacity but be separated by slow or relayed network links. A model may need dense compute on one processor while its attention state or sparse experts live elsewhere.

Existing research demonstrates benefits of attention tiling [R02](REFERENCES.md#r02), paged state management [R01](REFERENCES.md#r01), prefix reuse [R04](REFERENCES.md#r04), speculative execution [R03](REFERENCES.md#r03), compiler search [R07](REFERENCES.md#r07), phase disaggregation [R05](REFERENCES.md#r05) and remote tensor transfer [R14](REFERENCES.md#r14). **These are prior-art mechanisms, not original inventions claimed here.** Zerogravity asks a systems question: can their useful *classes of optimization* coexist under one set of mathematical and state/resource contracts, without paying the cost of a generalized interpreted workflow engine at execution time?

The resulting design has two outward-facing requirements. At the developer level, new models, mathematical operators, kernels, device types, media tasks and topologies should be added through narrow interfaces. At the user level, a supported local model should be usable with a single command, and many named models should be served through one predictable interface, with complex details visible only when requested.

### 1.1 Problem statement

We seek a runtime architecture capable of minimizing cost for a supported task over a given physical topology, subject to a correctness and security contract:

```text
Select an admissible execution plan P for model M, task T and topology H
that optimizes latency, useful throughput, memory and energy,
subject to:
  exact registered model/operator/state semantics;
  caller-selected numerical and sampling policy;
  physical resource capacity, data access and device qualification;
  valid state transitions, cancellation and output ordering;
  bounded compilation/runtime overhead and recovery behavior.
```

No single plan is optimal for all inputs. A speed-oriented GPU kernel may be slower at decode batch size one than at prefill. A distributed model might fit in aggregate memory but lose interactive speed to network round trips. The goal is **plan selection and specialization under explicit truth constraints**, not a universal assertion that more parallelism always helps.

### 1.2 Scope

**In scope, architecturally:** typed model semantics, source validation, reference execution, specialized compiled regions, task-specific loops, CPU/GPU/NPU and graph accelerators, multi-model routing, stateful serving, remote execution and storage, authenticated network transport, and resource/quality governance.

**In scope as later optional extensions:** training/fine-tuning through versioned parameter/gradient tasks, additional accelerator architectures, large cluster orchestration, specialized media pipelines and broader API standards.

**Not implied:** execution of arbitrary unknown checkpoint architectures, automatic compilation of proprietary device kernels in Rust, compatibility with all vendor cloud models, unrestricted agent tool execution, or demonstrated performance leadership.

---

## 2. Architecture principles

The design is guided by seven constraints.

**Axiom A — mathematical semantics precede hardware.** A trained operator must have an exact registered meaning, shape, position convention, source quantization and effect contract. A file parser recognizing a tensor type does not make an unknown model executable.

**Axiom B — task control is not model math.** Sampling one token, scoring a document, transcribing audio and iterating a denoiser have different stopping conditions, state frontiers and output validity. A shared executor should not require a fake next-token interface for every task.

**Axiom C — specialization replaces closed regions, not entire engines.** A provider may implement a GEMM tile, a fused layer, a model stage or a whole compiled graph if its externally visible values/effects match the original semantic region. It cannot introduce an independent model registry, session writer, allocator or HTTP server.

**Axiom D — state publication has one authority.** Workers can execute and prepare provisional state; a TaskCoordinator publishes a new logical session root only after the required domains and events agree. Output becomes visible only after the corresponding root publication.

**Axiom E — resources are physical and time-dependent.** Memory addresses are not necessarily free RAM, GPU allocations have asynchronous lifetimes, and data resident on another machine is not zero-cost local state. Admission and device-local allocation are distinct responsibilities.

**Axiom F — distributed placement is optional, measured and trusted.** More devices and machines can increase capacity without increasing single-request speed. Remote execution is chosen only when the workload, network, source rights and recovery contract permit it; a private tunnel is not equivalent to RDMA.

**Axiom G — simple experience, explainable decisions.** Users can run or serve a named local model without learning a compiler IR, manually distributing layers or starting a cluster. Every meaningful nonsecurity configuration can be examined and overridden at a valid lifecycle boundary.

These principles yield a specific thesis: **composability is achieved by fixing what each component may own, not by introducing a plugin abstraction for every internal implementation detail.**

---

## 3. The minimal execution spine

Figure 1 summarizes the proposed system. Arrows represent logical lowering and control; the diagram does not imply a host round trip for every operator or token.

```text
  Local CLI / Rust SDK / API
              |
  Request validation + ModelCatalog / exact alias / ModelRouter
              |
  Artifact / ModelDefinition ---------- Trusted TaskDriver
              |                               |
              +------ SemanticProgram --------+
                       (SIR: math + state effects)
                            |
             legal region transforms, provider selection
                     (temporary compiler views)
                            |
                  ExecutableBundle
    (compiled kernels/graphs + async commands + shape guards)
                            |
         Topology / PlacementPlan / ResourceArbiter
          (coarse admissions, local device subpools)
                            |
          TaskCoordinator / StepPlan / RegionWorkers
          (GPU, CPU, NPU, AOT graph, network peers)
                            |
       prepared domain versions + true ready events
                            |
                 one PublishRoot
                            |
       committed typed outputs + ModeReceipt
```

*Figure 1 — Zerogravity's proposed architectural ownership and compilation flow.*

### 3.1 Two enduring representations

The first representation, **SemanticProgram**, records *what* the model computes: typed tensor and structured values, precise mathematical operators, dimensions, positions, numerical policy and explicit state effects. It supports a reference evaluator and is the basis for correctness tests.

The second, **ExecutableBundle**, records *how and where* a legal closed semantic region executes: prepared kernel or accelerator program handles, shape guards, resource lifetimes, copies, events, collectives and allowed fallbacks. Drivers and topology may require several compiled variants; those are managed as bounded caches.

The conceptual optimizer stages remain useful but need not be separate enduring formats:
- **Region transformation** finds legal fusion, tiling, layout changes, expert grouping or independent output-row partitions.
- **Kernel/program selection** checks shape, precision, driver, ISA, topology, state and evidence for eligible implementations.
- **Physical command planning** lays out asynchronous copies, reservations, submissions, producer-consumer fences and completion events *within* the compiled bundle.

This separation draws general inspiration from extensible compiler research [R06](REFERENCES.md#r06), explicit asynchronous resource modeling [R13](REFERENCES.md#r13) and versioned semantic operations [R12](REFERENCES.md#r12). It does not require embedding an external compiler runtime. The concrete design intent is to remove interpreted semantic graph traversal from latency-sensitive steady-state execution.

### 3.2 Closed-region substitution

A **closed region** has declared logical inputs, outputs, mutable effects, numerical conditions and a compatible fallback boundary. The compiler can ask several implementation providers to prepare it. One may supply a portable CPU implementation; another may supply a fused GPU graph; another may consume a whole model stage in an AOT accelerator compiler.

An aggressively optimized provider is eligible only if it preserves the semantic contract, accepts its shape/dtype/quant, has a valid state bridge and resource plan, and meets safety/quality policy. Some alternative implementations produce slightly different floating-point reductions; equivalence of *mathematical operator* does not automatically mean bit-identical output across hardware. Numerically different but qualified execution is separate from changing the trained model itself.

**Fallback is a composability test.** Disabling a specialized implementation must not require a different model server. If physical state layouts are incompatible, a fallback may require snapshot conversion or replay at a committed boundary rather than an unsafe pointer cast.

### 3.3 Shape-bounded compilation

Accelerator code often specializes batch size, sequence length, quant block, tensor strides, route capacity and attention regime. ExecutableBundle therefore carries shape predicates and bands, not a new kernel for every observed context length. On a guard miss, the runtime selects a prepared generic region, compiles a legal variant outside the latency-critical path when allowed, or reports a precise unsupported shape. It never launches code on an unvalidated shape.

**Prediction:** a bounded set of common shape regimes plus direct device handles can reduce compilation churn and CPU dispatch overhead while retaining rare-shape correctness. This must be measured in a real model, not inferred from the representation alone.

---

## 4. AI tasks as distinct control policies over one executor

A **TaskDriver** owns coarse, trusted task control: which stage executes next, the loop boundary, an output unit, the currently committed frontier and cancellation. It does not implement a general permissionless workflow language.

For language generation, it renders and validates prompt tokens, performs prefill, then iterates decode or target-verified speculative steps. For embeddings it encodes and pools; for speech recognition it handles audio windows and transcript boundaries; for TTS it chains acoustic and vocoder stages; for diffusion it advances latent/timestep state until a complete output can be decoded. Video and multimodal tasks may interleave stages, maintaining their own temporal validity.

A task may use multiple different models, such as encoder plus reranker or target plus draft. Each logical model remains separately identified and admitted. **Multiple models in a task are not replicas of one model.**

**Multimodal model-family stress test (v5 design proposal, 14 October 2026):** The fundamental ownership contracts above accommodate text, speech, image, video, structured decisions and compound models, but the v4 prose alone does not fully specify their execution semantics. A proposed additive contract introduces typed media values and rational timebases, source-verified component assemblies, codec/quantization transforms, non-token decision heads, denoising/flow iteration, and multi-track synchronized StateRoot frontiers. These prevent incompatible assumptions such as assuming a large image-generation checkpoint's generation is either purely AR or purely DiT without auditing its checkpoint-specific source path, mapping CTC/Transducer speech to a text token loop, or treating synchronized audiovisual generation as independent video plus TTS. The same SemanticProgram, ExecutableBundle, TaskDriver and sole PublishRoot authority remain; the execution spine is **not** being replaced. See the [proposed unified multimodal execution contract](../.agents/docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md) and [author-source model research atlas](../.agents/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md). Native execution of these additional named checkpoints is not implemented.

The TaskDriver calls compiled model regions through the common device/resource system. Where correct, a **device-native StepProgram** can perform multiple causally dependent operations internally—including routing, sampling or verification—before host inspection, avoiding a mandatory CPU readback at every token. This cannot be promised for every model, grammar or media loop. Unsupported modes retain a correct host-controlled path.

Externally authorized retrieval, tools and multi-agent workflows belong to an **application orchestration boundary above** TaskRequest, not to tensor operators or a hidden shell inside the TaskDriver. This preserves inference-engine safety and keeps the mandatory runtime small.

A future optional **GradientProgram** could express backward operators and transactional ParameterVersion updates. Ordinary inference sessions would remain bound to an immutable checkpoint/adapter generation. This is an extensibility seam, **not** a claim to support training today.

---

## 5. State consistency is a primary execution contract

Many serving optimizations depend on modifying state: KV pages, sliding caches, compressed attention, recurrent matrices, sparse indexers, token-history lookups, sampler/RNG and grammar state. Treating these as implicit mutable buffers makes speculative rejection, prefix forks, cancellation, migration and distributed execution difficult to reason about.

Zerogravity proposes a **logical StateRoot** containing a versioned reference to every required state domain at the same committed task frontier.

### 5.1 Prepare, then publish once

The transition is:

```text
Begin(epoch, committed_root)
  -> execute into private / COW / rollback-safe provisional state
  -> Prepare each required domain and validate common frontier
  -> wait for actual device, copy, IO and peer-ready events
  -> TaskCoordinator checks expected old root and session epoch
  -> PublishRoot(new complete root) exactly once
  -> release committed output events in order
  -> retire old physical resources after their true last-use events
```

**No state domain or device command publishes visible session state independently.** If the second domain fails preparation, the original root remains authoritative; private mutations are aborted or reconstructed. A physical buffer may still be active after a host timeout: its lease must remain held or quarantined until safely quiescent.

This is **atomic logical visibility**, not a claim that all GPU memory writes occur atomically across devices, nor a free distributed durability guarantee. An implementation needs private/COW tails, compatible checkpoint replay or carefully proven undo operations to ensure the published root never references half-mutated state.

### 5.2 Prefix sharing and speculative verification

A prefix-cache hit is valid only if the *entire required model state* can resume from the same causal frontier under an exact source/quant/adapter/template/position/tenant/grammar identity. Matching visible text alone is insufficient. Copy-on-write snapshots allow efficient compatible forks, but cache eviction cannot invalidate a reader holding a live lease.

Speculative decoding proposes candidate tokens, checks them against the authoritative target and commits only the accepted corrected prefix. When advertised as target-distribution preserving, sampling and RNG state must follow a valid verifier algorithm [R03](REFERENCES.md#r03). Approximate alternatives require a distinct explicit quality mode; better speed from altered trained top-k or reduced indexer semantics is **a changed model**, not a transparent optimization.

### 5.3 Streaming and remote failures

Committed output carries a monotonically ordered per-session sequence. A client may receive an event and disconnect before acknowledging it: the runtime can promise ordered **attempted** delivery and an optional authenticated replay cursor, but not exactly-once reception without a separate durable protocol.

Across remote machines, workers prepare versioned state shards under coordinator and placement epochs. The session coordinator alone publishes the new root after all required participants are ready. A lost node, peer lease or old coordinator must be fenced; without durable consensus and checkpoint recovery, the safe behavior may be to stop or replay. **Automatic transparent failover is not an inherent property of a private tunnel.**

---

## 6. Resource ownership and efficient execution

Physical admission and fast allocation operate at different timescales. A global **PhysicalResourceArbiter** accounts for mandatory model weights, adapter/draft/encoder models, KV/recurrent and other mutable state, expert slots, prefix caches, compiler program residency, scratch, DMA staging, SSD/remote IO, OS headroom and multiple concurrent tasks. It decides whether a model/session/placement can be admitted and coordinates evictable capacity.

A **DeviceBackend local pool** performs frequent allocation and reuse from approved reservations with generation-tagged BufferLeases. Retire events track outstanding GPU/NPU/IO readers. A single global mutex on every matmul scratch allocation or token would defeat the high-concurrency design. Conversely, allocating directly from each backend without a shared physical ledger would overcommit a multi-model or shared-memory system.

These ideas follow the general problem of dynamic attention state management described in [R01](REFERENCES.md#r01), but the architecture extends state accounting to hybrid recurrent domains, multiple models and heterogeneous physical memory classes.

**Resource caveat:** no userspace process can guarantee unrelated processes will never change available OS memory. The enforceable goals are conservative admission, pressure observation, bounded buffers, safe failure and recovery—not an absolute claim that the machine can never OOM.

---

## 7. Hardware universality without pretending devices are equivalent

The provider interface adapts to the **minimum efficient execution granularity of the hardware**:

| Executable kind | Native physical unit | Typical specialization scope |
|---|---|---|
| Direct kernel | CPU/GPU/NPU kernel or tile | one op or fused region |
| Captured command graph | prepared device submissions | repeated shapes, decoder or denoiser island |
| Ahead-of-time device graph | compiler-generated closed subgraph | whole layer/model stage |
| Statically scheduled dataflow | compiler-placed on-chip program/fabric | full pipeline or partitioned model |
| Managed device session | opaque physical state under a *verified* state bridge | only qualified programs; often restricted |

A CPU/GPU kernel can run within a simple device worker. A TPU-like graph backend may compile a whole semantic stage into a program with shape guards and its own device-internal schedule [R15](REFERENCES.md#r15). A wafer-scale system may place a dataflow pipeline across on-chip compute and stream weights from elsewhere [R16](REFERENCES.md#r16). Zerogravity should not emulate every microoperation of such hardware with a host RPC or claim native kernel source access when only a vendor compiler is available.

Supported compiler and driver APIs, executable source rights, device program state snapshots, compile/upload/warmup costs, internal memory and collectives are all **capabilities to verify**, not presumed from a product name. A remote text-generation service that exposes only input/output and no trustworthy mathematical state bridge is an **external TaskServiceAdapter**, not an equivalent native implementation of arbitrary closed semantic regions.

### 7.1 Hardware topology matters

A coherent CPU/GPU workstation shares physical RAM and bandwidth [R18](REFERENCES.md#r18); a datacenter GPU uses independent HBM and fast peer links; a TPU pod uses its own interchip topology [R15](REFERENCES.md#r15). GPU virtual addressability is not necessarily spare physical memory. Numerical formats must be identified precisely: differently scaled FP4 formats or temporary low-precision compute are **not** interchangeable model storage artifacts [R17](REFERENCES.md#r17).

The system therefore treats compute domains, memory tiers, links, compiler domains, driver versions and power/safety constraints as separate topology properties. Backend selection must be based on actual qualified capabilities and measured task costs.

---

## 8. Distributed execution: place computation, parameters, state and caches independently

Most distributed systems begin with a single model partition: layers, tensors, experts or pipeline stages. Zerogravity proposes a more general **PlacementPlan** with four orthogonal maps:

1. **ComputePlacement** locates semantic operators, layer ranges, attention cores, FFN/experts, encoder/denoiser stages or graph programs.
2. **ParameterPlacement** locates trained dense/shared/expert weights, adapters, immutable lookup tables and packed artifacts.
3. **StatePlacement** locates each mutable session/layer KV, recurrence, indexer, grammar or media state shard under versioned leases.
4. **CachePlacement** locates optional immutable reusable prefix snapshots and derived artifacts. A presence hint does not grant authority to mutate live session state.

A **TransferPlan** joins the maps with explicit activations, state snapshots, partial reductions, copies, collectives, memory reservations and authenticated transport events. These are views within ExecutableBundle—not another durable IR or independent cluster inference engine.

### 8.1 Representative topologies

**Colocated execution** keeps layers, weights and state on one machine and remains the latency baseline.

**Layer pipeline** partitions model layer groups over machines, typically with each layer's KV/recurrent state colocated with that layer's computation. It transfers activations at stage boundaries rather than the full cache every token. It may enable a model too large for one node, while adding serial per-token hop latency.

**Attention/FFN disaggregation** keeps attention and its potentially large KV state on a memory-rich worker, with projections/experts on another compute-rich worker. It exchanges compact queries, hidden activations and results; this can be better than moving large caches but may suffer repeated cross-network calls. Operator-level and P/D disaggregation are extensively explored in prior work [R05](REFERENCES.md#r05) [R10](REFERENCES.md#r10).

**Remote prefix cache** hydrates one immutable compatible snapshot from a cache worker, then computes locally. Recompute may be cheaper than transferring gigabytes over a constrained link.

**Sequence-sharded attention** places disjoint token-range KV shards on attention workers and merges partial softmax outputs. For ordinary softmax attention each shard returns a local maximum score, shifted exponential denominator and weighted-value numerator; global rescaling reconstructs the attention result in real arithmetic. Positions, causal masks, finite precision, global selection and state updates must be correct. The same algebra does **not** automatically partition recurrent or learned sparse indexer state [R08](REFERENCES.md#r08) [R10](REFERENCES.md#r10).

**Prefill/decode separation** places prompt processing and token generation on different workers, transferring the *full compatible hybrid state* at a safe committed frontier, not merely plain transformer KV [R05](REFERENCES.md#r05).

**Tensor/head/expert parallelism** uses collective communication or compact routed rows on physically suitable links. A bandwidth-starved tunnel usually cannot sustain per-layer allreduce at datacenter-like performance.

### 8.2 Network and trust

An opt-in **PeerAgent** on another authorized machine reuses the same compiled-region executor and physical admission system; it is not a separate public model server. The control plane handles node identity, capabilities, authorization, placement epochs and lease/failure events. The data plane chooses actual eligible local DMA/RDMA or bounded reliable encrypted transfers, with source/destination leases and flow control [R14](REFERENCES.md#r14).

An encrypted overlay can connect machines through direct peers or relays, but does not create GPU-RDMA, universal coherence or low-latency bandwidth. Effective link rate, RTT/P95 jitter, copy/crypto costs, loss and egress are inputs to placement [R22](REFERENCES.md#r22). Private prompt, weight and state export requires explicit user/tenant/model rights; the existence of a peer does not grant permission to send it all model inputs.

Relocation takes place only at a compatible committed TaskFrontier: reserve and warm the destination, transfer/validate all required state, fence the old writer and publish a new placement epoch. A lost coordinator or network partition may require fail-stop/replay rather than magical live failover.

### 8.3 The performance condition for distribution

Distribution is worthwhile only when increased compute capacity, memory availability or overlapped work outweighs additional communication and recovery costs. A useful *rough model*, not a scheduler formula, is:

```text
T_task(P) ≈ longest critical dependency path of:
    region compute
  + transfers (effective bytes / measured bandwidth)
  + link RTT and synchronization
  + queue, cache hydrate and program warmup
  + state publication and output delivery
subject to correctness, physical capacity, trust and latency constraints.
```

Legal parallel execution reduces the critical path only where independent device/transport work overlaps. A large activation transferred once at a layer boundary is different from a remote read of growing KV **on every token**. A slow-link distributed plan can be a useful *capacity mode* even when single-request generation speed decreases. This is an honest and important product distinction.

---

## 9. Built-in multi-model service and local UX

Users should not have to operate a cluster scheduler to use one local model. The proposed terminal surface begins with:

```sh
zerogravity run ./model.gguf
zerogravity run coding
zerogravity serve
zerogravity models list
zerogravity inspect coding --explain-plan
```

*Illustrative, not implemented or a frozen public interface.*

The built-in model router manages **four distinct identities**: an immutable RegisteredModel checkpoint/quant/adapter; a versioned alias/profile carrying a friendly name and configuration; one or more physically admitted ResidentModel replicas/deployments; and per-request mutable TaskSessions/StateRoots.

A catalog may contain many model definitions without allocating their tensors. Concurrent residency is bounded by real physical resource capacity. The manager deduplicates cold loads, reserves before loading, warms an executable when possible, serves other resident models concurrently and releases idle instances only after active sessions, device events and state leases are safe.

**Exact-model routing is the default.** Requesting a named model never silently selects another checkpoint, quantization or adapter because the original is cold or overloaded. Balancing among *equivalent* replicas is a different operation, preserving session/cache affinity and the selected numerical contract. A policy alias may intentionally select a different model only when explicitly configured and disclosed. One sharded deployment spanning several machines is not the same as several replicas.

The server exposes one model-aware API surface over the same executor as the CLI. An initial **OpenAI-compatible subset** would include model listing and chat completions with correct request/stream/finish/error semantics; embeddings need a validated encoder TaskDriver; Responses has distinct event and state-store requirements [R21](REFERENCES.md#r21). A local endpoint should not claim all cloud-specific features, built-in tools or conversation retention merely because a path exists.

Configuration is progressive: safe automatic defaults for `run`, model management and inspection for daily use, then typed global/model/alias/CLI/request profiles, placement, routing, numeric, hardware and security controls when needed. Hard model semantics, physical safety and tenant authorization always take precedence over ordinary overrides.

---

## 10. Quality and security model

The architecture distinguishes four kinds of claims:

| Claim | Required evidence |
|---|---|
| **Semantic equivalence** | exact source model formula, shapes, positions, attention/router and all state effects |
| **Numerical agreement** | kernel/source dtype and quant conditions, reference tensors/logits, justified error tolerances |
| **Task quality** | independent model/task fixtures under realistic prompts, contexts, audio, image/video or scores |
| **Sampling/distribution fidelity** | exact target verifier algorithm where promised; RNG/grammar state and rejected branch rollback |

A faster model with reduced expert top-k, altered sparse selection or new lossy checkpoint is not the same model merely because its responses look plausible. Alternative numeric quality modes must be visible and testable.

Security follows the same ownership architecture. Checkpoint files are untrusted data, not arbitrary executable code. Model-generated tool calls are output data, not shell permissions. Compiled device programs require source/toolchain trust. Remote workers require explicit enrollment and data-access rights. Local API listeners default to loopback; external exposure needs intentional authentication/TLS and restricted model-management controls. Prefix caches and metrics must not leak tenant context or hidden model inputs.

**No absolute hardware fault prevention is claimed.** Unsafe shared power/fabric configurations and unknown device program sources must be disabled until specifically qualified; device DMA can outlive a host timeout and requires proper quarantine or reset.

---

## 11. A falsifiable evaluation program

The architecture is a proposal. Demonstrating its value requires an implementation and independent measurements. In particular, **composability is a testable property**, not just a diagram.

### 11.1 Functional milestones

1. **Reference semantics:** parse one real trusted checkpoint and tokenizer; validate exact target logits/state and produce a correct CPU result.
2. **Compiled physical execution:** run the same model on a qualified GPU using a prepared executable, safe buffer/event lifetime and a forced generic fallback.
3. **Atomic state:** inject a failure in one of several state domains and prove no partially published root or speculative output.
4. **Extension drill:** add a second model operator and a new kernel provider without changing unrelated HTTP, model registry, allocator or session owner.
5. **Non-token task:** run an encoder or mocked iterative media driver through the same executor without fake autoregressive state.
6. **Multi-model product:** one-command direct run, same-engine router server, exact aliases, safe concurrent residency/replica balancing and official client compatibility tests.
7. **Distribution:** reproduce a single model across two authorized workers, per-layer state colocation, safe transfer/migration and peer failure behavior; separately test optional remote cache and attention partition.

### 11.2 Performance measurements

For each supported model/artifact/quant/device/task combination, capture:

- time to first **valid committed** output, total task completion and P50/P95/P99 tail latencies;
- useful throughput at concurrency 1, 2, 4, 8, 16 and beyond, with native batching and fairness;
- program compilation/warmup and cold versus warm model load;
- kernel/device occupancy, source/numeric agreement and device/host synchronization overhead;
- actual peak physical DRAM/VRAM/HBM, model+KV+scratch/graph cache, cache hit/miss, SSD/network bytes;
- energy, CPU host overhead, thermal/clock conditions, SDK/compiler/driver versions and exact topology;
- load-balancing behavior for multiple models, replicas, output streaming and queue contention;
- network direct, encrypted direct and relayed path performance, capacity gains **separate from** generation speed.

A benchmark claim should be associated with exact source checkpoint/hash, model/adapter, prompt/context, sampler/output type, execution plan, driver/hardware and full task quality. Baselines must use matched semantics. Model-specific work may outperform a generic path and still lose to an external specialist; publishing both positive and negative outcomes is essential.

### 11.3 Explicit hypotheses rather than results

**H-A:** prepared, device-native execution reduces CPU synchronization and dispatch overhead for eligible models.

**H-B:** closed-region substitution allows extreme kernel performance without additional model-serving engines.

**H-C:** coordinated memory admission plus device-local allocation improves multi-model concurrency and reduces preventable resource errors.

**H-D:** independent compute/state/cache placement enables some previously infeasible model/context sizes and improves SLOs on suitable fast networks.

**H-E:** a small, versioned task API can add another model, accelerator or task with limited change radius and without breaking prior workloads.

Each hypothesis can fail under particular hardware or models. Success is determined by reproduced end-to-end results, not chosen vocabulary or source-author benchmark numbers.

---

## 12. Implementation and evolution strategy

A usable system should precede a large framework. The initial implementation should begin as **one Rust library and one CLI binary**, split into additional crates only where target compiler, security or build constraints justify it. The first vertical slice is a real supported model, trusted artifact parser, CPU reference, minimal semantic/effect representation, one task driver, simple legal region/provider, asynchronous buffer/command checker, one physical GPU and a committed output.

The second slice proves **architecture reuse**: another model/op, a missing fast-kernel fallback, a non-token task and controlled physical resource sharing. Multi-model routing and one loopback API then use the same engine; distributed execution progresses from a simulated remote worker and an authorized two-node layer split to more demanding attention/state and collective topologies.

Full TPU/static-dataflow, advanced media pipelines, high-availability clustering, native accelerator compiler toolchains and gradient training remain **separately qualified extensions**. They should not inflate the startup or runtime cost of a single CPU/GPU text request.

The [Engineering Specification](ENGINEERING_SPECIFICATION.md) states exact component contracts, model/task/device/placement interfaces and failure tests. The [Implementation Playbook](../.agents/plans/README.md) organizes the preserved 24-phase roadmap into bounded, independently verifiable work packages. Prior-art licenses and historical decisions remain auditable.

---

## 13. Limitations and open engineering questions

This proposal cannot guarantee universal inference superiority. Known risks include low-bit GPU/accelerator code-generation efficiency, dynamic shape compile cost, numerical behavior of fused kernels, high-overhead abstraction interfaces, failure recovery of opaque device-managed state, transient pressure in unified-memory systems, poor network/tunnel links, and inconsistent model-family/checkpoint semantics. A narrow hand-tuned implementation can outperform a general system on its favorite shape; our claim is that such an implementation *should be integrable as a candidate* without duplicating the rest of the serving runtime.

Some device vendors expose a compatible graph compiler or an opaque model API but no independently implementable Rust device kernel target. A Rust host cannot honestly claim a fully Rust-authored native accelerator compiler on that basis. Storage/snapshot and model weight redistribution rights can constrain distributed placement. Network-exactly-once results and automatic coordinator failover require additional durable protocols and are not included by default.

Training/fine-tuning is intentionally a future parameter-version/gradient task seam rather than a hidden default requirement. The project may later decide to specialize for selected AI modalities or accelerator families based on actual demand. Source registry choices, stable API levels, ABI/compiler policy, default model, model downloads, security deployment and service configuration are not all frozen.

Finally, publication of a design is **not** a substitute for implementation artifacts. This whitepaper is ready for technical review as a proposed system design; any future experimental-results edition must add real measurements, reproducible sources and independent quality evaluations.

---

## 14. Conclusion

Zerogravity proposes a **single composable AI execution spine** that spans model semantics, optimized regions, accelerator programs, asynchronous resources, state transactions, model serving and distributed placement. The organizing decision is to keep ownership narrow: one canonical mathematical program, one prepared physical execution plan, task-specific control, authoritative session-state publication, global resource admission with local fast allocators, and interchangeable qualified providers.

A new mathematical model changes its model definition and genuinely novel operators. A new accelerator changes region lowering and its physical capability adapter. A new task supplies a task driver and validated output state. A new placement changes a costed physical plan and transport. A new API changes the typed ingress/egress adapter. **None should require a new model-serving engine.**

The corresponding user promise is equally important: a supported model can be started with one command, while every meaningful specialization and distributed decision can be inspected and controlled when needed.

This is a concrete and falsifiable architecture for evolving AI execution systems. Whether it becomes a leading runtime will depend on carefully implemented kernels, trusted state/resource mechanics, benchmark discipline and the practical cost of adding the next generation of models and hardware.

---

## References and reproducibility

Full bibliography: [References](REFERENCES.md). The academic and primary-source material covers memory-paged serving, IO-aware attention, target-authoritative speculation, structured serving, phase disaggregation, typed compilers, accelerator and transport architectures, local model UX and API contracts. **Names and code licenses are retained solely as attributed prior art; zerogravity's component names and executable design are independent.**

**Documentation release:** architecture v4.3, manuscript version 0.1 (12 October 2026). **Implementation status:** a packaging-only Rust binary and release/CI scaffolding partially advance P00; the **inference engine and P01–P23 remain NOT_STARTED**, and no user hardware/model/tunnel benchmark is represented as performed here. Figures are architectural illustrations, not screenshots of running software.


---

# Zerogravity — Integrated Engineering Specification
## Executable contracts for a modular AI runtime

**Specification edition 1 · Architecture v4.3 · 12 October 2026**
**Classification:** authoritative *integrated design* for implementation agents, not working code or a frozen public ABI.
**Audience:** Rust engineers, model/kernel/compiler engineers, security reviewers, release maintainers and autonomous coding agents.
**Companion:** [Whitepaper](WHITEPAPER.md), [Implementation Playbook](../.agents/plans/README.md), [Requirements Traceability](../.agents/plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md), [Reference Bibliography](REFERENCES.md).

> **Build rule:** Treat the mathematical contracts, state/resource ownership and rejection/fallback behavior below as requirements. Rust snippets and command syntax are **pseudocode to clarify interfaces**, not preapproved modules, crate organization or backward-compatible API commitments. Actual tests/physical measurements are necessary before status changes to FUNCTIONAL, STATE_SAFE or PERFORMANCE_QUALIFIED.

## Contents

- [ES-00. Scope, authority and document discipline](#es-00-scope-authority-and-document-discipline)
- [ES-01. Minimal dependency boundaries and identity model](#es-01-minimal-dependency-boundaries-and-identity-model)
- [ES-02. Trusted artifacts, registered mathematics and source quality](#es-02-trusted-artifacts-registered-mathematics-and-source-quality)
- [ES-03. Trusted TaskDrivers, typed outputs and application boundary](#es-03-trusted-taskdrivers-typed-outputs-and-application-boundary)
- [ES-04. Compiler, closed regions and qualified providers](#es-04-compiler-closed-regions-and-qualified-providers)
- [ES-05. Physical resources, worker protocol and device execution](#es-05-physical-resources-worker-protocol-and-device-execution)
- [ES-06. Exact logical state transactions and output publication](#es-06-exact-logical-state-transactions-and-output-publication)
- [ES-07. Model catalog, resident instances, router and live service](#es-07-model-catalog-resident-instances-router-and-live-service)
- [ES-08. Distributed placement and authenticated peer execution](#es-08-distributed-placement-and-authenticated-peer-execution)
- [ES-09. User-facing CLI, SDK, HTTP and configuration](#es-09-user-facing-cli-sdk-http-and-configuration)
- [ES-10. Security, licensing, error taxonomy and observability](#es-10-security-licensing-error-taxonomy-and-observability)
- [ES-11. Required invariants and reviewable implementation tests](#es-11-required-invariants-and-reviewable-implementation-tests)
- [ES-12. End-to-end execution walkthroughs](#es-12-end-to-end-execution-walkthroughs)
- [ES-13. Implementation and proof sequencing](#es-13-implementation-and-proof-sequencing)
- [ES-14. Acceptance and architectural sustainability](#es-14-acceptance-and-architectural-sustainability)
- [ES-15. References and formal source of truth](#es-15-references-and-formal-source-of-truth)

---

## ES-00. Scope, authority and document discipline

### ES-00.1 Purpose

This document connects the full source-of-truth architecture into an **implementable system specification**. It answers: what entities exist, who owns state, what data crosses boundaries, which operations are legal, how failures are handled, how models/devices/tasks/remote peers extend the system, and what tests establish completion.

The project root is `/home/pvl/spaces/abird/src/zerogravity/`. Its `.agents/docs` directory holds depth specifications, `.agents/plans` holds user decisions/roadmap/gates/source status, and `docs` holds the public publication/implementation dossier. The external `/home/pvl/spaces/abird/research/inference` corpus is **read-only** unless specifically authorized.

**Precedence when documents disagree:**

1. Latest explicit user requirements in [Decision Register](../.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md) and live verified code/tests (once source exists); a new user decision may revise design.
2. **This integration specification**, [Modular Reference Architecture](../.agents/docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md), [Composition Contracts](../.agents/docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md) and [current Master Plan](../.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md).
3. Detailed current normative subsystem specs for precise operators, numeric and hardware behavior; newer explicit v4.x corrections supersede earlier appended examples.
4. [Current implementation roadmap](../.agents/plans/IMPLEMENTATION_ROADMAP.md), [Stage0 gates](../.agents/plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md), [experiments](../.agents/plans/EXPERIMENT_PROGRAM.md), [release criteria](../.agents/plans/RELEASE_ACCEPTANCE_GATES.md). They define work and **prove nothing until run**.
5. Retained design reviews and source-specific research: **attributed non-normative context, not implementation authority**. Superseded snapshot bodies remain in Git history.

In an apparent contradiction, **record it and choose the smallest contract-consistent implementation**, rather than silently inventing source semantics or conflating physical device execution with logical session commit. Research source names are not core Rust API names.

### ES-00.2 Release status and support ladder

As of the initial manuscript, there was no source runtime. **Repository update (12 October 2026):** a dependency-free **Rust packaging/bootstrap CLI** with `--help`, `--version` and explicit unimplemented model/server commands plus Cargo/Nix/release scaffolding now exists; **there is still no inference-engine implementation, model execution, GPU/NPU/TPU program, serving API, published CI artifact, benchmark or Git repository**. P00 is **PARTIAL** (packaging/tooling only); P01–P23 are NOT_STARTED. Future capability reporting is **per exact combination** of model checkpoint/quant, TaskKind, operator/shape/context, hardware/driver and numeric mode:

```text
PLANNED
  -> REFERENCE (source/reference mathematics implemented and tested)
  -> COMPILES (on a real target, if relevant)
  -> FUNCTIONAL (full task runs)
  -> STATE_SAFE (transactions/cancel/failure qualified)
  -> QUALITY_VALIDATED
  -> PERFORMANCE_QUALIFIED (matched real hardware/tasks)
  -> PRODUCTION_QUALIFIED (security/availability/release)
or BLOCKED / UNSUPPORTED / UNSAFE_DISABLED for concrete reasons.
```

A simulated graph-only provider or fake multi-node topology may pass architecture-interface tests but cannot be labeled a physical GPU/TPU/network implementation. Do not report an unmeasured source-author speedup as a zerogravity achievement.

### ES-00.3 In and out of the mandatory core

Mandatory first executable: **one library plus one CLI binary**, trusted parser/ModelDefinition, small SemanticProgram, reference math and effect/state protocols, one trusted TaskDriver, one RegionExecutionProvider form, compiled device execution and enough ResourceArbiter for safe admission, one model-to-user-output vertical slice. One CPU path must build without GPU compiler/model download.

**Optional after measured need:** additional vendor graph/wafer program providers; network peer transport and placement; per-model replica scaler; long-retention response store; high-availability quorum; public dynamic plugin ABI; entire task workflow language; full autograd/optimizer training stack. Existing upstream inference servers are *not* mandatory dependencies.

### ES-00.4 Public versus internal format stability

Only explicitly published service/SDK/serialization versions can be backward-compatible public contracts. SIR and ExecutableBundle are enduring **architectural concepts** but may begin as internal Rust types; no promise of externally serializable SIR before implementation. Region/Kernel/Command transforms may be transient compiler views and need not become separate dialect files. State snapshots and ModelArtifact hashes require versioning as soon as persisted. Compiled GPU/TPU driver handles/pointers are never persistent user artifacts.

---

## ES-01. Minimal dependency boundaries and identity model

### ES-01.1 Logical composition and control flow (not literal crate dependencies)

```text
                     CLI / SDK / HTTP adapter
                               |
                      validated TaskRequest
                               |
       ModelCatalog -> ModelRouter / exact binding / admission
                               |
    ModelDefinition + TaskDriver -> SemanticProgram / registered effects
                               |
                    compiler + region providers
                               |
               ExecutableBundle + physical placement
                               |
              TaskCoordinator / per-session StateRoot
                               |
        Device/IO/Remote RegionWorkers + local device pools
                               |
         prepared candidate states + real event readiness
                               |
              TaskCoordinator publishes one StateRoot
                               |
                  committed output -> adapter

  ResourceArbiter: coarse physical reservations at admission and
                   step boundaries; leases enforced by device pools.
```

This is a **logical request/control and ownership diagram**, not a Rust dependency graph: the ModelCatalog and model semantics are constructed/validated before route admission where necessary, and compiler variants may be prepared and cached at model load. The diagram's purpose is to distinguish **request-level routing**, compiled device dispatch and state publication; it does not imply a per-token traversal or compilation step. Avoid circular imports by putting shared IDs, effects and immutable metadata in small foundational modules. Compiler code must not depend on HTTP models, and model adapters must not choose a GPU by string name. ResourceArbiter may be used by runtime and router, but one physical budget owns reservations. The worker can receive compiled handles + lease IDs, not clone a full task history.

The executor can be statically linked first; optional backend feature flags avoid linking unavailable vendor runtimes into CPU-only builds.

### ES-01.2 Canonical identities — what changes when?

| Identity | Meaning | Change triggers |
|---|---|---|
| **ArtifactKey** | exact source tensor/config/shard/tokenizer/template/sidecar provenance and stored quant | new checkpoint, changed tensor bytes or adapter version |
| **SemanticKey** | exact registered op formula, versions, position/state effects and required numerical semantics | new operator formula/schema |
| **TaskKey** | TaskDriver stage/output/stream and task-specific state contract | new task program or stream schema |
| **ModelBinding** | immutable source + quant + adapter/profile revision and TaskKind/numeric policy | resolved at admission |
| **AliasRevision** | human name/profile mapping generation | user/admin alias update; **new routes only** |
| **ResidentModelId / DeploymentId** | physical loaded program/weight placement, perhaps sharded across peers | replica/load/placement lifecycle |
| **ReplicaGroupId** | group of equivalent source/model semantics, *not* arbitrary models | replica creation/removal |
| **SessionEpoch + StateRootId** | authoritative TaskSession writer generation and all-domain committed state | safe root publication |
| **StateShardGeneration** | remote/local physical per-domain version and owner lease | shard migration/reallocation |
| **PlacementEpoch** | frozen compute/parameter/state/cache topology used by current plan | committed migration/replan |
| **BundleCacheKey** | semantic region, codegen/compiler/driver, shape class/numeric and physical layout | code upgrade/shape/ISA change |
| **RuntimeBinding** | current row/parameter slots, SessionEpoch, live leases and events | **each step**; never a compiler cache key |

The same trained source can have multiple ModelProfiles and separate ResidentModel deployments, but cannot silently become a new model source when a request is already running. One distributed deployment spanning four GPUs is one **replica**. Two fully loaded copies of the same exact model are two replicas. A target+draft task binds **different logical model roles**, not replica copies.

### ES-01.3 Configuration provenance

Each setting has an explicit scope, type, valid range, mutability boundary and constraints. Priority of allowed user-facing inputs is documented from safe qualified defaults through system/user/profile/alias/CLI/request controls. **Security floors, exact immutable checkpoint/model math and physically safe admission are hard constraints regardless of precedence.** A user might change sampler temperature for a request, but an in-flight model quant, state layout or destination cluster peer is not changed by an unvalidated request field.

A `config show --effective`/inspect path must return value + source + disallowed reason without leaking passwords, API keys, peer addresses or private user data.

---

## ES-02. Trusted artifacts, registered mathematics and source quality

### ES-02.1 Trusted model source pipeline

```text
explicit local file or approved registry reference
  -> bounded ArtifactReader + content integrity/license
  -> config and tensor/quant/shard + tokenizer/template validation
  -> validated ModelDefinition and exact SemanticOpRegistry
  -> immutable SemanticProgram + reference vectors
  -> legal physical compile candidates
  -> admitted ResidentModel with stable ModelBinding
```

Unknown GGUF dialect, safetensors metadata, tensor name/shapes, quant block, trained routing formula, tokenizer pretype or model template must fail with `UnknownModelOp/UnsupportedQuant/BadArtifact` and exact diagnostic. Recognizing an archive and reading tensors is **not** proof it can generate correct tokens. Model registry downloads must be explicit/approved, atomic/resumable/size bounded with hashes and rights; no arbitrary executable model repository code.

Source formats, quant and model families are specified in [Formats and Quantization](../.agents/docs/FORMATS_QUANTIZATION_AND_LOADING.md), [Model Semantics](../.agents/docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md) and [Product Artifact Pipeline](../.agents/docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md).

### ES-02.2 Semantic operator contract

A SemanticOp schema must specify:

- typed logical inputs/outputs and bound or symbolic shape constraints, ragged segments and strides;
- exact mathematical formula and trained parameter roles, position/attention mask and model-specific selected-indexer/router decisions;
- source stored dtype/quant, compute numeric policy, output dtype and explicitly tolerable nonassociative reductions;
- read/write *effects* on named StateDomains plus causal order and permitted region cuts;
- independent portable/reference implementation and source-model test vectors;
- whether a partition algebra exists (e.g., masked softmax shard reduction) and its legality tests;
- allowed fallback and state-layout conversion/replay requirements.

High-level semantics represent complex attention/recurrent/MoE/stateful operations; compiler may lower their **pure internals** to matmul/gather/pointwise/reduce without hiding effects. ModelVersion should not be switched through a server-level `if model_name == ...` branch. An unfamiliar model built from existing exact operators adds ModelDefinition/recipe and checkpoint tests; a new operator family first adds source mathematical reference.

### ES-02.3 Numeric correctness levels

These contracts must be tested independently:

1. **Semantic correctness:** trained math, attention mask, position, expert top-k, recurrence and source artifacts.
2. **Numerical tolerance:** actual data representation, accumulation/reassociation, block scaling and layer/logit agreement.
3. **Model/task quality:** checkpoint and quant against trusted independent prompts, long context, tool, audio, image/video or encoder tasks.
4. **Stochastic target distribution:** sampler/RNG/verifier state and accepted branch; exactness only for a mathematically valid target-authoritative algorithm.

Stored checkpoint quant, lossless on-device packing, temporary compute encoding and derived requantized source are **four different provenance states**. Never call a model changing its trained router selection merely a faster equivalent kernel.

### ES-02.4 Versioned mutable model parameters (future)

Default inference uses immutable ParameterVersion. Future GradientProgram/TrainStep may produce provisional gradient/optimizer state and publish a new ParameterVersion. Existing inference sessions remain pinned to previous source/adapter/compiled plan until explicit state-compatible cutover; **no default autograd engine or distributed training WAL** is required in the first release.

---

## ES-03. Trusted TaskDrivers, typed outputs and application boundary

### ES-03.1 TaskDriver scope

A TaskDriver controls trusted coarse stage transitions, not tensor arithmetic or an unrestricted agent workflow. It validates TaskRequest, binds one or more RegisteredModel roles, defines per-stage/loop required effects, output `StreamContract`, `TaskFrontier`, deadlines and cancellation, and advances only at semantic stage boundaries.

Illustrative contracts:
```rust
trait TaskDriver {
    fn validate(&self, req: &TaskRequest) -> Result<TaskSpec>;
    fn start(&self, req: TaskRequest, root: &StateRoot) -> Result<TaskCursor>;
    fn next(&self, cursor: &TaskCursor, completed: Option<&StageCompletion>)
        -> Result<StageIntent>;
    fn prepare_commit(&self, cursor: &TaskCursor, result: &ProvisionalResult)
        -> Result<TaskCommitCandidate>;
}
enum StageIntent {
    Run(CompiledStageId, StageInputs),
    ParallelKnown(Vec<CompiledStageId>, JoinContract),
    WaitForInput(InputWaitId),
    Done(FinishReason),
}
```

A device-native StepProgram may internally execute repeated stages/iterations where all needed semantic effects, sampling and shape guards are supported. **TaskDriver does not need to be called for every GEMM.** Control may still pass through the host when tools/grammar or unsupported GPU steps require it.

### ES-03.2 Task families and frontiers

| Task | Principal stages | Committed unit | Stateful effects |
|---|---|---|---|
| Text generation | render→prefill→decode/target verify→stream | verified token or structured output item | KV, recurrence, indexer, sampler/RNG, grammar |
| Embedding and rerank | tokenize/encode→pool/score | score/vector record | optional encoder cache |
| ASR | window/audio preproc→encoder→decode/align | verified transcript span/time range | acoustic and optional token state |
| TTS | text condition→acoustic model→vocoder | completed PCM/encoded audio chunk | voice/speaker/RNG/acoustic |
| Image generation/edit | condition→iterate denoiser/flow→decode | final image/compatible verified result | timestep, latent and RNG |
| Video/audio | temporal stages, codec, sync and mux | complete ordered frame/window/chunk | temporal/modality alignment |
| Composite compute | typed trusted stage graph across models | task-defined result | individually bound model roles |
| Future training | forward→backward→optimizer step | published new ParameterVersion | gradients, optimizer and model generation |

Not every type of output is a token; limits/fairness must use typed work units rather than pretend media frames are language tokens. **The presence of a TaskKind in design is not proof of a runnable model/codec.** Only qualify real source task instances with reference outputs and resource checks.

### ES-03.3 External actions and agent orchestration

Prompt-originated tool descriptions may be passed to a language model and generated function calls may be returned as structured data. A TaskDriver and SemanticOp **never execute filesystem/process/network tools merely because the model requested them**. RAG, repositories, web, external user accounts and multi-agent workflow side effects belong above TaskRequest in an **independent permissioned application layer**, with explicit authorization/tenant isolation. This keeps core model execution general yet minimal and avoids embedding a second workflow runtime.

### ES-03.4 Output validity

TaskDriver declares whether an intermediate step is publishable. A generated image's latent after step 4/50 is not necessarily a valid image; a completed transcript span or TTS PCM chunk may be emitted while later chunks compute. Only output corresponding to a successfully published logical StateRoot is emitted. Stop sequences, UTF-8 framing, structured tool messages and media chunk boundaries require codec-specific terminal logic.

---

## ES-04. Compiler, closed regions and qualified providers

### ES-04.1 One semantic program, one compiled plan

**Mandatory canonical source program:** typed SemanticProgram (SIR) and effect schema.

**Mandatory prepared execution object:** an immutable ExecutableBundle containing verified region implementations plus typed command, event, resource and fallback plans.

**Transient internal views:** region selection/rewrite (RIR), per-target kernel/program candidate (KIR), and a CIR builder whose resulting physical dependency DAG is held inside the bundle. Four permanently serialized IR formats, four interpreters and one trait factory per IR are **not** required.

Compiler passes may fuse pure math, create shape-band kernels, partition independent projection rows, group MoE routes, choose quant packing and place a whole region on AOT/dataflow hardware. They cannot silently drop state effects or change trained model selection.

### ES-04.2 ClosedSemanticRegion and provider choice

```rust
struct RegionContract {
    semantic_key: SemanticRegionKey,
    inputs: Vec<ValueType>,
    outputs: Vec<ValueType>,
    effects: StateEffectContract,
    numeric: NumericContract,
    runtime_shape_guard: ShapeConstraintSet,
    fallback: Option<ReferenceRegionId>,
}
enum ExecutableKind {
    NativeKernel,
    CapturedCommandGraph,
    AheadOfTimeDeviceGraph,
    StaticallyScheduledDataflow,
    ManagedDeviceSession, // only with proven state bridge
}
trait RegionExecutionProvider {
    fn capabilities(&self) -> ProviderCapabilities;
    fn candidates(&self, region: &RegionContract, topology: &TopologySnapshot)
        -> Vec<RegionCandidate>;
    fn prepare(&self, candidate: &RegionCandidate,
               budget: &CompileBudget) -> Result<PreparedExecutable>;
}
```

A provider chooses **minimum efficient closed-region granularity**: one operation, fused layer, full encoder/denoiser stage, whole model or multi-device programmed fabric. It reports supported op/quant/shape/control/snapshot/failure, target ISA/compiler runtime/firmware, topology, compile/load/warmup/program residency and numeric evidence.

The native-kernel form can generate a Rust-owned architecture-specific device function. An AOT graph form may call an approved vendor compiler consuming a validated *temporary interchange graph*; it does not turn the engine into a foreign inference server. A static dataflow compiler may own device-internal micro-scheduling and SRAM placement. A managed opaque model text API lacking credible operator and StateBridge access is **not** a RegionExecutionProvider—it is an external application TaskServiceAdapter with separately declared contract.

### ES-04.3 ShapeEnv and variant caching

Every executable candidate guards static rank, dynamic min/max/divisibility, strides/alignment, ragged route offsets, source stored quant and compute encoding, device program version, state schema, task regime (prefill/decode/verify/encoder/denoiser), graph capture eligibility and resource footprint.

Before launch:
1. bind concrete ShapeEnv/request values to a candidate;
2. verify numerical, state, topology/driver and source/quant compatibility;
3. reserve required buffers/graph slots;
4. choose a compiled eligible variant;
5. otherwise use verified generic implementation, convert/replay state at a legal boundary or return typed error.

Do not compile a fresh model graph for every context length, per-token expert ID or media frame. Expert IDs/token lengths are runtime data where the target provider supports them. Bound source compilation cost and plan cache, and never serialize raw pointers or driver handles into a persistent state snapshot.

### ES-04.4 Compiled device StepProgram

A StepProgram can be a prepared graph/region/loop with persistent parameter and index buffers, valid iteration bound, device-side routing/sampling/verification when supported, and a readiness/completion record. Host TaskCoordinator may prepare independent work while device executes, but **cannot advance authoritative state or silently assume token dependency** before the actual candidate is ready.

Potentially faster modes are **conditional**: if a grammar requires host parsing at each token, the correct implementation uses a host-controlled mode and reports it. Profiling must measure CPU↔GPU sync and queue cost alongside kernel throughput, not merely assume one graph equals zero overhead.

### ES-04.5 Resource/command dependencies (CIR)

```text
Acquire/Reserve (typed lease)
  -> Copy/Import/Prefetch/Pack
  -> SubmitNativeKernel / SubmitGraph / SubmitProgram
  -> WaitAtFirstUse (host/device/peer ready events)
  -> Join/Collective/PublishPhysicalResidency
  -> ReadyForPublication (candidate state and outputs)
  -> asynchronous Retire/Release only after last use
```

**CIR has no authority to publish semantic TaskSession state.** A device event marked Ready is necessary but not sufficient for all-domain PublishRoot. Transfers across GPU/NPU/storage/remote peers include resource lease generations and actual coherence/ordering, not just host completion of an enqueue call.

### ES-04.6 Fallback and implementation invariants

A fast whole-layer/model kernel can replace generic math when it produces compatible state and output at the declared boundary. If a physical layout differs, fall back at a checked conversion or committed replay, not unsafe pointer reinterpretation. A missing optimized provider never forces a second model server. No region may be enabled by default solely because its vendor claims speed or a microbenchmark is faster; measured full task quality, memory and SLO are required.

Relevant detailed specs: [Semantic Compiler](../.agents/docs/SEMANTIC_IR_AND_COMPILER.md), [Region Execution Families](../.agents/docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md), [Device Kernels](../.agents/docs/DEVICE_KERNEL_AND_CODEGEN.md), [Async CIR](../.agents/docs/ASYNC_RESOURCE_COMMAND_IR.md) and [Task/Compiler Refinements](../.agents/docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md).

---

### ES-04.7 Proposed multimodal extension: typed media clocks, component assemblies and non-token task semantics (v5 review)

**Design only, not current implementation or a new enduring IR.** The existing TaskDriver/TypedValue/StateDomain abstractions support other task regimes conceptually, but source-faithful support for contemporary speech/image/video/decision/low-bit models additionally requires:

1. **ValueDescriptor/ClockDomain:** typed audio samples/mels/RVQ codebooks; image/video latents, encoded media and structured decision scores; rational clock units and stable sample/frame timelines.
2. **ModelAssembly/TypedPortEdge:** independently loadable verified conditioner, encoder, predictor, vocoder/VAE, decision head and media codec components, preserving one source model assembly identity, with explicit state effects and cross-component resource placement.
3. **IterativePolicy/TrackFrontier:** true task-specific token decoding, CTC/RNN-T/TDT ASR, nested acoustic codebook AR, source-timestep flow/denoise solver, temporal video reconstruction, non-token typed scoring and full-duplex input/output lanes. Correct sampler/RNG/expert/sparse-mask semantics are not optional implementation choices.
4. **AudioVideoSync/CommitGroup:** a StateRoot may contain more than one causal clock. The coordinator alone publishes complete, playable output groups after all model, codec, device and IO readiness events; no partially valid AV frames, revisable ASR hypothesis or incomplete acoustic-codebook payload may be mislabeled as final.
5. **TensorEncoding/ActivationTransform:** source quant codec and required activation transform (including PTQ1_0/PQ2_0 packed ternary plus block Hadamard) are orthogonal to semantic model topology and must be checked before compiled region specialization.
6. **ScoreFiniteSchema/ExternalTaskServiceAdapter:** local typed-decision model logits are not autoregressive JSON, and several proprietary hosted generative services are authorized external task services, not pretend native RegionExecutionProviders.

All additions must be statically testable against fake source-model/codec/clock fixtures before introducing real weights, GPUs or cloud credentials; retain source and numeric qualification across all mixed-model components. The architecture should still have two enduring representations (SemanticProgram and ExecutableBundle), one coordinator writer per task session, one physical resource authority and one user-facing model router. Supporting contracts and model-by-model evidence: [unified multimodal v5 proposal](../.agents/docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md), [source model families](../.agents/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md). No image/audio/video/typed-decision/ternary model checkpoint is claimed operational in Zerogravity at this stage.

---

## ES-05. Physical resources, worker protocol and device execution

### ES-05.1 Two levels of resource ownership

**Global PhysicalResourceArbiter:** physical admission/reservations, per-model/session/task/tenant quotas, OS safety margin, caches with reclaim policies, multi-device memory and program residency. It is the **one logical resource authority**; it does not acquire a global lock for every kernel temporary buffer.

**DeviceBackend local pool:** fast slab/page allocations and preallocated slots under a reservation, with `BufferLease{allocation_id,generation,tier,access,last_use_events}`. It may manage GPU local VRAM, mapped/coherent UMA, pinned host pages, on-chip SRAM or approved remote device allocations. Leases are retired **after actual device and IO quiescence**, never merely when a request handler times out.

```text
TopologyProbe + physical OS/cgroup/device headroom
       -> Global Reserve(model/task/session/step ceiling)
       -> Device-local subpool / IO staging allocation
       -> generation-tagged BufferLease(s)
       -> compiled command uses, event dependencies
       -> Ready / Failed / potentially live DMA quarantine
       -> retire and release budget only when physically safe
```

All allocations of model weights, experts, token and modality state, snapshot COW, compile graph images, trained draft/adapters, SSD lookup, copy and scratch must be accounted for. Virtual GPU addressability/GTT is **not** a measure of free DRAM. Third-party OS/driver allocations can change pressure after admission; fail closed and replan/evict safely, rather than claiming an absolute no-OOM guarantee.

### ES-05.2 Device capability and safety record

Each DeviceBackend supplies a validated `DeviceCapabilities` including compute architecture/instruction formats, execution kind, physical memory/coherence/addressability, async stream/event/graph features, local pool capabilities, driver/firmware/compiler versions, topology/links, device safety qualification and observed performance bands. A device's existence does not imply it is safe for arbitrary GPU+NPU concurrent power use or that low-bit native arithmetic matches stored source quant.

Potential hardware-wide hangs mean the affected configuration is **UNSAFE_DISABLED** until isolated physical qualification; no automatic privileged fabric-clock, BIOS, IOMMU or kernel-driver alterations.

### ES-05.3 WorkEnvelope and completion protocol

Illustrative internal messages:

```rust
struct WorkEnvelope {
    session: SessionId,
    attempt_epoch: SessionEpoch,
    expected_root: StateRootId,
    bundle: ExecutableBundleId,
    shape_band: ShapeBandId,
    bindings: RowAndParameterSlots,
    resource_reservation: ReservationTicketId,
    input_events: Vec<EventId>,
    output_budget: WorkOutputBudget,
}
enum WorkerReply {
    Submitted { ticket: TicketId, event: EventId },
    Complete { ticket: TicketId, ready_events: Vec<EventId>,
               provisional: PreparedCandidateId, stats: DeviceStats },
    Failed { ticket: TicketId, reason: WorkerError,
             may_have_live_dma: bool },
}
```

Messages should be compact IDs and stable row/buffer tables, not a copy of model graphs or entire token histories. Workers own physical context/stream/compiled handles; TaskCoordinator owns session logical state. A duplicate or late `WorkerReply` with stale epoch is ignored for state publication, but its physical allocations stay leased until quiescent. Queue ingress, output buffers and remote transfer credits must be bounded.

**Per-device concurrency:** compatible TaskSessions may share resident weights and device-native batches, while per-model/TaskDriver StateRoot is independently versioned. Unrelated models cannot be combined into one mathematical batch just because tensors have the same shape. A long request must not monopolize the CPU task scheduler, GPU resource pool or HTTP output queue.

---

## ES-06. Exact logical state transactions and output publication

### ES-06.1 StateRoot semantics

One `TaskCoordinator` is the **single logical writer for each TaskSession or explicitly bounded shard of sessions**; it is not one mandatory process-global OS thread or physical allocator. It owns `SessionEpoch, StateRootId, TaskFrontier, output_seq` and cancellation/attempt epoch.

A `StateRoot` is an immutable manifest of all required domain-version handles: KV and recurrent matrices, sparse indexer/ngram/history, sampler/RNG, grammar and tool/message state, multimodal position/latent/task state, and (future) explicit optimizer parameter versions. A domain may be absent if the model/task genuinely doesn't use it; a prefix lookup must check *all required domains* for compatibility.

### ES-06.2 Four-step all-domain transaction

```text
Begin(old_root, attempt_epoch)
   1. pin immutable source root and physical reader leases
   2. execute into private/COW or validated reversible provisional state
Prepare(provisional, intended_frontier)
   3. validate every domain schema/position/numeric and same frontier
   4. require real device/IO/remote Ready cohort and lease generations
PublishRoot(expected_old_root, prepared)
   5. only TaskCoordinator verifies epoch and publishes one complete root
   6. generate committed output events (session, epoch, sequence)
Retire/Abort
   7. release stale candidate or old buffers *after* true last-use fences
```

If any `prepare` step fails, the original root remains visible and **no speculative/rejected output may be streamed**. One domain cannot call a public mutating `commit()` independently. CIR device commands may indicate ReadyForPublication but **never** publish the TaskSession root. An O(1) host metadata root swap does not mean O(1) GPU recurrent state copying: provisional implementations must have a real efficient COW/replay/copy contract and corresponding cost.

### ES-06.3 Speculative and asynchronous hazards

Speculative target verification may accept zero, one or several proposed tokens. Only those accepted and any target-corrected output contribute to committed sampler/grammar, recurrent, KV, indexer and token-history state. Device-native multi-token progress is legal only where the sampler/RNG/grammar and stop/position semantics have been validated; a general host-loop fallback remains correct.

Cancellation before Commit abandons provisional changes. Cancellation after successful PublishRoot retains previously committed results and stops future work. A late GPU event from old epoch cannot mutate a newer root. If a driver/remote DMA remains active after timeout, the resource must be quarantined or the relevant device reset safely rather than freed/reused.

### ES-06.4 Prefix sharing and state compatibility

A `StateCompatKey` must bind exact checkpoint, stored quant/semantic op schema, adapter generation, tokenizer/template and canonical token/position/media prefix, task/grammar/RNG semantics, snapshot layout/codec and tenant/security domain. A cache hit provides the **last common resumable frontier**, not just the longest matching text. Partial compressed/recurrent state groups may force a shorter prefix and replay suffix.

Immutable snapshots may be shared via COW or content-addressed references where authorized; mutable remote live StateShardRef is **not equivalent to an immutable prefix-cache hint**.

### ES-06.5 Output transport is a different guarantee

Output becomes eligible to emit only after PublishRoot. The service emits ordered `OutputEvent(session_id,epoch,seq,kind,payload)` and applies typed stage-specific completion/partial chunk policy.

On an HTTP/tunnel disconnect, the client may have received a chunk whose ACK was lost. The default defensible guarantee is **ordered, at-most-once live delivery attempt**, not exactly-once remote receipt. Optional authenticated resumable cursors require a bounded/durable output-log design and client deduplication. Remote rank prepare/commit is similarly not an automatic durable distributed transaction.

### ES-06.6 State transaction test oracles

Required unit/fault oracles:
- three independently prepared state domains where second preparation fails → root unchanged;
- accepted speculative prefix length 0..N and RNG/grammar equal to exact target oracle;
- cancellation before/after PublishRoot; no leaked uncommitted user output;
- repeated snapshot/fork/COW and full-context prefix partial reuse;
- device/remote event arrives after stale epoch; not reused state or premature buffer free;
- lost remote Ready ACK, wrong quant/adapter/schema, coordinator partition; fail-stop or safe replay rather than split-brain;
- client disconnect before and after event delivery; ordered output sequence and honest uncertainty.

Detailed current contracts: [State/worker protocol](../.agents/docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md), [Hybrid state cache](../.agents/docs/STATE_CACHE_AND_TRANSACTIONS.md), [Invariants](../.agents/docs/INVARIANTS_AND_FAILURE_SEMANTICS.md) and [Distributed protocol](../.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md).

---

## ES-07. Model catalog, resident instances, router and live service

### ES-07.1 Four model-serving entities

1. `RegisteredModel`: exact trusted immutable source checkpoint/config/quant, ModelDefinition, tokenizer/template/sidecars, supported task and semantic capability. It may be listed while unloaded.
2. `ModelAlias/ModelProfile`: human-facing versioned name and typed defaults for context, sampler, task, hardware/placement and resident policy. Alias revision changes affect **future request resolutions only**.
3. `ResidentModel/Replica/Deployment`: physically admitted/warmed weight/program instance, perhaps itself sharded across several devices/peers. Several equivalent source instances form a replica group.
4. `TaskSession`: mutable logical StateRoot and TaskDriver per user/tenant/stream, bound to exact model and task identity for its lifetime.

Many registered models do **not** imply infinite simultaneously loaded resident instances. Memory fit is constrained by actual weight and context state, compiler programs, device scratch and OS margin. A distributed single model across four machines is **one deployment**; two copies of an equivalent model are two replicas; an embedding+rerank task or target+draft uses two distinct model roles, not alternative replicas.

### ES-07.2 Exact source route, then compatible replica

The ModelRouter operates on **request admission**, not on every token. It first resolves the exact model alias + revision and validates TaskKind, source quant, adapter, numeric policy, tenant rights and requested output. It then chooses an eligible *semantically equivalent* warm/new replica using queue, projected P95, cache affinity, existing StateRoot location, physical capacity, safety and distributed permissions.

**No silent different-target route** for an exact model request. If a configured `auto` policy explicitly allows selection among different models, actual target source/quality must be reported and session state cannot be naively shared across models. A new source quant is a different artifact even if its public name looks similar. Active stateful sessions remain sticky or migrate only with valid complete state snapshot/fencing at a committed frontier.

### ES-07.3 Model lifecycle and resource accountability

```text
REGISTERED -> VERIFYING -> ADMITTING -> PREPARING -> LOADING
        -> WARMING -> READY -> BUSY / IDLE -> DRAINING -> UNLOADING
                                   |                       |
                              retained lease             UNLOADED
          any stage -> FAILED / UNSUPPORTED / BLOCKED_BY_POLICY
```

When 100 requests arrive for one unloaded model, deduplicate model preparation into **one** verified resource reservation/load operation and a bounded set of waiting futures. Continue serving unrelated already warm models while cold model compile/load/IO proceeds.

Keepalive/TTL, preload/pin and scale-to-zero are configurable. Under pressure, unload safely idle/unused model and evict optional caches before refusing; **never evict live unsnapshotable state, active GPU graph or in-flight DMA**. A model not fitting exactly can be refused, queued, or placed on authorized peers—not silently converted to lower quality or replaced by another model.

### ES-07.4 Router and TaskCoordinator do not duplicate scheduling

Router selects model+replica+admission at coarse boundaries; TaskCoordinator schedules model/task rows, batching, speculation and state commits. Compatible model/adapter/TaskKind/numeric sessions may be physically batched, while unrelated models can run concurrently only when physical resources permit. Per-model queue budgets and fairness prevent giant cold loads from starving small interactive requests. Router cannot take a global per-token lock or re-encode each step through a second HTTP hop.

### ES-07.5 Hot alias reload and session consistency

Updating a profile or alias creates an immutable new revision; an admitted session holds the old `ModelBinding` and source/template/StateCompatKey through its stream unless deliberately migrated with exact semantics. An alias removed by an administrator must not free an active session's source or graph leases prematurely. Deleting blobs from a model store must respect aliases, active model deployments, cached derived packs and snapshot references.

Detailed [Model Router and Residency](../.agents/docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md).

---

## ES-08. Distributed placement and authenticated peer execution

### ES-08.1 Four orthogonal placements in one physical plan

A `PlacementPlan` binds:
- `ComputePlacement`: semantic region/layer/attention/FFN/expert/task stage and qualified device program owner;
- `ParameterPlacement`: immutable source/packed weights, adapters, sparse routed experts and external large lookup rows;
- `StatePlacement`: authoritative versioned per-session mutable KV/recurrent/indexer/sampler/media state shards and owner leases;
- `CachePlacement`: immutable snapshots/prefix or encoder feature copies (advisory directory) and derived artifacts;
- derived `TransferPlan`: activation/state/weight/copy/partial reductions/collectives with physical transport and event dependencies.

These maps are a view within ExecutableBundle/CIR bound to a `TopologyEpoch` and `PlacementEpoch`, **not another enduring semantic IR**. ModelDefinition and TaskDriver do not change merely because the same closed region executes on a peer rather than locally. A distributed RegionExecutionProvider may own a whole rank/fabric internal program, but it cannot publish TaskSession state.

### ES-08.2 Supported classes of placement

| Mode | Compute and state location | Transfer behavior | Gate |
|---|---|---|---|
| Local colocated | full model/stage + live cache on one host | none | default reference performance |
| Layer pipeline | layer group and its own KV/SSM colocated on each peer | activation boundary per step/chunk | correct same-model logits/state, serial hop cost |
| Attention/FFN split | stateful attention beside KV; FFN/expert where weights/compute fit | query/activation/result per affected layer | exact op/state, P95 link and batch |
| Remote state hydrate | cache snapshot moved once to local compute | large initial state transfer | full hybrid StateCompatKey, transfer vs recompute |
| Remote direct state reads | compute on A, state bytes on B | potentially growing KV read per step | only on physically qualified fast fabric |
| Prefill/decode | full state changes owner at phase boundary | bulk KV+recurrent+indexer+task state | receiver reserve, complete schema and placement epoch |
| Token-range attention | ordinary softmax attention partial at each KV shard | query and compact summary + reduction | operator-specific algebra and numerics |
| Tensor/head/expert parallel | per-rank weights and state, or selected experts | collective/allreduce/scatter/gather | high-bandwidth links, same math and rank fencing |
| Mixed media/task | model stages or codecs on separate workers | stage outputs/latents/audio/frame | exact output frontier, privacy, latency |
| Whole graph/fabric | compiler-owned multi-device program | program submission and external ready events | state bridge and topology/safety |

These modes are **candidate options**, not a promise that any legal combination is fast. A high RTT relayed tunnel may make per-layer attention/FFN splitting unusable while allowing a few large layer groups as a capacity solution.

### ES-08.3 Exact token-range attention composition

An attention operator may expose an explicit `PartitionAlgebra` (not assumed by all attention types). For each query and independently masked KV token-range shard `i`, compute:

- `m_i` — maximum valid attention score in shard;
- `z_i` — sum of exponentials of local scores shifted by `m_i`;
- `n_i` — weighted value numerator under the same shift.

The reducer obtains `m = max_i(m_i)`, `Z = Σ_i z_i exp(m_i − m)`, `N = Σ_i n_i exp(m_i − m)`, and the attention result `N/Z` when `Z > 0`. Empty/all-masked shards contribute zero mass under carefully defined negative-infinity handling. This is a **real-arithmetic softmax identity**, not a guarantee of bitwise equivalence under different floating reductions. Positions, GQA/MQA, RoPE, causal/sliding masks, score biases and operator-specific source kernels must be validated.

Sparse global top-k, compressed attention, learned indexers and GDN/KDA recurrence do **not** automatically inherit the same partition legality. The compiler must reject unknown global selection/recurrence cases instead of returning superficially plausible output.

### ES-08.4 Topology measurement and cost-aware solver

A topology snapshot records for each authorized node/device: ISA/compiler/program capabilities, physical RAM/HBM/UMA/OS headroom, SSD/cache and program memory, and for each link: *directional effective bandwidth by transfer size*, RTT/P95 jitter, loss/MTU, data copy/crypto cost, direct/relay mode, physical RDMA/collective eligibility, tenant/privacy and egress restrictions.

An optimizer compares the **critical path** of full TaskProgram execution. Approximate one transfer's time as `payload_bytes/effective_rate + RTT + staging_and_crypto + remote_queue`, but calculate independent overlap and repeated per-token sync explicitly. It also accounts for compile/load/warmup and cache source-hydrate. **Never automatically distribute solely because another peer advertises more free memory.**

One model may be *capacity enabled* by a distributed placement while obtaining worse C1 decode tokens/s; reporting and SLO mode must distinguish these outcomes.

### ES-08.5 Peer protocol and tunnels

A remote machine runs the **same authorized closed-region worker** in PeerAgent mode, not a separate model server. It exposes narrowly scoped capability advertisement, resource reservation, trusted artifact/program preparation, state/activation transfer, region execution, health and lease fencing. It does not accept arbitrary shell/process/model-provided Python code.

Control plane is authenticated and bounded. A user may explicitly enroll already trusted machines with a private tunnel or direct authenticated link; network reachability does **not** grant permission to send model weights, prompts, activations or KV. The bulk data plane chooses actual physically qualified direct copy/RDMA or bounded encrypted streams. **A VPN/tunnel is not RDMA**, and relayed topology latency must be measured. Control and data planes may select different eligible links, but both have explicit peer identity, model/tenant access and versioned operation bounds.

Transfer source/destination allocations are leased until verified transfer/device completion. A host socket write or timeout does not imply RNIC/GPU DMA quiescence. Credit-based bounds protect KV/weight staging buffers; streaming output and device tasks have their own fairness limits.

### ES-08.6 Remote state and failure fencing

A remote mutable state shard handle contains `SessionEpoch, PlacementEpoch, StateShardGeneration, StateCompatKey, owner_identity, lease` and requested committed frontier. A worker validates all of these and returns provisional versions/Ready events; TaskCoordinator alone publishes the global root. An eventually consistent cache presence hint cannot substitute for an authoritative shard lease.

Migration:
1. freeze at legal **committed frontier**;
2. reserve/prepare destination and transfer/check entire compatible state;
3. wait for required events and verify model/position/numeric identity;
4. fence the old state owner, update placement root once under coordinator epoch;
5. retire old physical resources only after safe completion.

A network partition can stop progress; without explicitly built durable leader election/checkpoint/output ACK protocol, **fail-stop or replay** from known committed history rather than creating split-brain writers or claiming exactly-once client delivery. The same physical worker may be selected as coordinator for one session and be an ordinary remote worker for another; authority is scoped to each session epoch.

Detailed current specifications: [Distributed Placement](../.agents/docs/DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md), [Remote Peer Protocol](../.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md) and [Distributed Overview](../.agents/docs/DISTRIBUTED_PARALLELISM.md).

---

## ES-09. User-facing CLI, SDK, HTTP and configuration

### ES-09.1 One engine behind every entry point

The *proposed* CLI is `zerogravity run <model>` for a local supported checkpoint or named alias; it instantiates the engine in process and emits interactive or piped output without mandatory daemon, account, cloud connection or manual device flags. `zerogravity serve` instantiates the **same engine** with a loopback model-aware router and HTTP adapters; the Rust SDK can embed that same library.

Optional reuse of a same-user verified local service socket is explicit and versioned; no sending private prompts to an unverified listener, silently installing system services, or modifying privileged network settings.

Other proposed commands include `models list/ps/import/pull/show/stop`, `inspect --explain-plan`, `config validate` and `config show --effective`. Command spelling, final port and profiles remain open product decisions until tested.

### ES-09.2 Scope of local profile and runtime settings

Versioned typed config resolves safe defaults, authorized service/user/global policy, model profile, alias/deployment, CLI flags and request-scoped allowed generation options. Semantic/source and security constraints are **non-overridable gates**:
- exact immutable checkpoint hash/quant/tokenizer/adapter and model equation;
- known task/grammar/sampling capability and session StateCompatKey;
- physical memory and device-safety qualification;
- permitted remote peers/data rights, listener auth and admin scopes.

Options with physical plan/model resident effects (quant pack, offload, context memory, graph capture, replica groups) require a safe new deployment or state migration; request sampler values can change only within validated per-request/session semantics. Every selected value is explainable with effective source, constraint and why a faster candidate was refused.

Config and JSON inputs are data: reject unknown security-affecting keys, oversized values, secrets in logs and out-of-scope profile aliases; do not run embedded config code.

### ES-09.3 OpenAI-compatible API is a conformance matrix

Initial intended endpoints:
- `GET /v1/models`: filtered authorized aliases/task capability, not leaked private paths/peer hardware inventory;
- `POST /v1/chat/completions`: exact model-native role template, task sampling/structured tool-call generation, correct ChatCompletions JSON and SSE deltas/finish/usage;
- `POST /v1/embeddings`: only when a real supported encoder/pooling TaskDriver passes quality/conformance;
- `POST /v1/completions`: optional raw completion after separate tests;
- `POST /v1/responses`: separately specified versioned subset, **stateless first**, typed Responses event stream and stored state only when actually implemented.

Endpoint presence does not imply that every cloud-provider feature works. An unimplemented `previous_response_id`, `store`, built-in web/file/computer tools, unsupported JSON schema/logprobs/audio or tool execution must return a **typed unsupported feature error**, not a successful response with changed semantics.

Tool call **generation** is structured model output. Authorization to execute a tool is separate application software above core inference; a model cannot grant itself network or shell permissions through a request field.

### ES-09.4 Streaming and client SDK tests

All compatible streams emit only **committed** output. ChatCompletions and Responses have **different SSE event shapes**, stop/finish and usage rules and must be tested with pinned official Python and JS SDK versions. UTF-8 split across tokens, stop markers across token boundaries, structured tool-call fragments, client backpressure, cancellation and failure after streaming begins are distinct conformance tests. An endpoint is “compatible” only for a documented **model × task × field × streaming × tested SDK** subset.

Status/error mapping should be stable for invalid source, unsupported model/quant/parameter/task, loading/deadline, physical budget, unauthorized model, overload, device failure and state incompatibility. Native administrator model/control endpoints require stronger authorization than an inference-only API key.

### ES-09.5 Bind, privacy and remote service policy

Default HTTP listener is **127.0.0.1/loopback**. External bind requires an explicit authentication/TLS or trusted reverse-proxy setup and per-tenant model alias visibility. Dummy SDK local API keys are not a remote security mechanism. Downloading models from the internet, sending to a peer, fetching arbitrary model-supplied URLs or persisting a conversation all require their own configured user policy.

CLI can expose simple progress for slow model warmup; expert `inspect` exposes source/quant/alias/model profile, device/remote placement, actual physical memory, cache availability, performance evidence and fallback reason without dumping private prompts or credentials.

Detailed [CLI, API and Config Contract](../.agents/docs/ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md), [Runtime Serving](../.agents/docs/RUNTIME_SERVING_AND_UX.md) and [Router and Residency](../.agents/docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md).

---

## ES-10. Security, licensing, error taxonomy and observability

### ES-10.1 Security threat boundaries

| Boundary | Threats | Required defense |
|---|---|---|
| Model/quant/tokenizer/sidecar file | malicious metadata, overflow, hidden executable model code | bounded parsers, verified source/manifest, no arbitrary remote model code |
| Device compiler/program | untrusted binary, source-license violation, driver/fabric crash | trusted code provenance, explicit device/source-language policy, safety qualification |
| TaskDriver/agent app | model-generated request to execute shell/web/file actions | core emits data; external permissioned application performs actions |
| Physical allocations | stale pointer, device live DMA, page alias/cross-session state | generation-tagged lease, effect and event checks, quarantine |
| Public model HTTP API | unauthenticated model/tenant enumeration, media URL SSRF, unbounded requests | loopback default, auth/TLS/limits, admin separation, private logs |
| Multi-model router | substituted model/quant, cross-tenant cache, eviction of live state | immutable binding/alias revision, StateCompatKey, resource admission and pressure gates |
| Remote peer/tunnel | unauthorized tensor/weight disclosure, stale node, split brain | explicit enrollment, end-to-end peer authorization, trust scope, epoch fencing and no implied RDMA |
| Durable snapshots and caches | leaked previous prompts, stale full-state compatibility | immutable versioned identity/tenant, safe retention, integrity and encrypted storage where policy demands |

The engine's Rust source and device-kernel language policy remains strict. A Rust host calling a vendor compiler/driver is **not automatically** equivalent to a Rust-authored native accelerator program. No project-specific source code is copied merely because a public article documents the idea; direct reuse requires exact-file source license, notices, artifact rights and developer approval.

### ES-10.2 Canonical failure categories

At minimum define typed failures for:

```text
UnknownArtifact / UnknownSemanticOp / UnsupportedQuant / UnsupportedTask
UnsupportedShape / NoLegalKernel / CompilerUnavailable / DeviceUnsafe
UntrustedArtifact / BadInput / Unauthorized / Forbidden / ResourceOutOfBudget
ResourceLeaseInvalid / DeviceLost / IoShortRead / TransferCorrupt
IncompatibleState / StaleEpoch / StateBridgeUnsupported
ModelNotFound / ModelLoading / NoCompatibleReplica / RequestOverloaded
Cancelled / DeadlineExceeded / OutputSchemaMismatch / InternalFailure
```

Every internal error must document **which state was committed and which provisional work was discarded**. A retry policy can retry a failed *uncommitted* work envelope or select a compatible fallback, but cannot retroactively un-emit an already delivered output event. A `ModeReceipt` records actual model/quant/plan/replica/shape/task/quality/fallback and state/transport profile as appropriate, with secure redaction.

### ES-10.3 Observability without telemetry leakage

Metrics include request queue, cold model load, TTFT/total latency/P95/P99, typed committed output units, draft acceptance and verifier cost, GPU/CPU utilization and host synchronization, quant/graph candidate, physical RAM/GTT/VRAM/SSD/pinned allocations, expert/remote cache hits, remote activation/state transfer bytes and P95 link delay, reload/eviction, model/replica use, device failures, memory admits/refusals, and cancellation/abort.

A full report should carry anonymized, safely redactable source/model shape and runtime plan identity. Default telemetry **must not contain prompts, user identifiers, hidden reasoning, audio/image samples, API keys, model weight bytes or remote RDMA keys**. Deep profiling is explicit because instrumentation changes performance. Counter labels should avoid high-cardinality user/session identifiers in unauthenticated metrics.

### ES-10.4 Operational safety versus impossible guarantees

Avoid these overclaims:
- “GPU-visible virtual memory is guaranteed available physical memory.”
- “A process timeout proves the GPU/NPU/DMA stopped using a buffer.”
- “A distributed coordinator root swap physically atomically changes all peer memories.”
- “A private tunnel provides RDMA or low-latency interconnect.”
- “A hosted text API is the same as compiling the model to a device.”
- “Every model file recognized by the parser can execute.”
- “API compatibility means every proprietary cloud feature works.”
- “No user request can OOM the OS under any circumstances.”
- “An architecture can guarantee fastest throughput without running benchmarks.”
- “An MIT repository license automatically covers all source subfiles, weights, device programs and patented technologies.”

These statements may be convenient in marketing but are neither scientifically grounded nor appropriate implementation requirements. The system must detect and report when it cannot meet the intended capability.

Detailed security and failure specs: [Security/Reliability](../.agents/docs/SECURITY_AND_RELIABILITY.md), [Invariants](../.agents/docs/INVARIANTS_AND_FAILURE_SEMANTICS.md) and [Numeric Quality](../.agents/docs/NUMERICS_QUALITY_AND_BENCHMARKS.md).

---

## ES-11. Required invariants and reviewable implementation tests

The following concise IDs are the **integrated implementation acceptance contracts**. They are derived from detailed v4.x specs; not new assertions of test completion.

| ID | Nonnegotiable invariant | Minimum evidence |
|---|---|---|
| **INV-01** | Unknown model operator, source quant, tokenizer or position math never executes as if supported | malformed/unknown artifact and independent source reference |
| **INV-02** | Every optimized region preserves its declared values, effect order and numeric policy | portable vs accelerated layer/logit/state parity; forced fallback |
| **INV-03** | No device worker/domain publishes committed session state | fail second-domain Prepare with original root intact |
| **INV-04** | Only one TaskCoordinator root writer per SessionEpoch; no old peer/step commits | out-of-order/stale WorkerReply and epoch-fencing fault injection |
| **INV-05** | State snapshots/prefix hits require all causal effect domains | 3+ domains and partial compatible frontier/adapter/grammar mismatch |
| **INV-06** | Output follows logical publication and is sequenced; failed draft never streams | SSE/client abort and accepted-prefix verifier tests |
| **INV-07** | No free/recycle while any GPU/NPU/peer DMA/IO reader is live | async delayed completion, stale generation, cancellation/quarantine |
| **INV-08** | Global physical reserve includes every source/model/context/scratch/cache tier while hot local allocations avoid global mutex | quota stress + concurrent resident model loads |
| **INV-09** | Unsupported shape/quant/ISA/codegen picks legal fallback or typed refusal | ragged/odd sizes, driver upgrade, forced kernel disable |
| **INV-10** | Runtime device worker executes prepared handles; no SIR/CIR AST interpreted per token | trace CPU commands/counters, compare direct mode to reference |
| **INV-11** | TaskDriver is independent of model-specific server and arbitrary tool execution | text plus non-token task, denied ExternalAction request |
| **INV-12** | Exact model alias never silently changes checkpoint/quant/adapter | alias change mid-stream, overloaded fallback refusal |
| **INV-13** | Router, catalog and model residency do not create a second token scheduler/allocator | direct `run` vs `serve` instrumentation; extension drill |
| **INV-14** | Equivalent replica route preserves full session StateCompatKey | same-model replicas, sticky state, cross-replica migration fail/replay |
| **INV-15** | No unauthorized model pull, external listener or remote peer execution by default | clean offline CLI, HTTP bind/admin and tunnel authorization tests |
| **INV-16** | Cache directory hints are never authoritative live mutable state | stale remote prefix hint vs valid StateShardRef |
| **INV-17** | Placement/state migration occurs only at legal committed frontier, with fenced old owner | induced network partition and half-completed cache migration |
| **INV-18** | Dynamic device/network topology is measured; overlay tunnel is not assumed RDMA | direct/relay link cost and transport capability tests |
| **INV-19** | Distributed attention shard algebra requires operator-specific mathematical proof | masked softmax positive/empty shard and denied unknown recurrence |
| **INV-20** | One TaskProgram may use multiple model roles under a shared budget without confusing those with replicas | encoder+reranker and target+draft budget/correctness |
| **INV-21** | External compiler/native device program is qualified by source, shape, state bridge and observed hardware | mock graph-only vs real kernel qualification matrix |
| **INV-22** | Unsupported API features/parameter semantics don't return successful misleading responses | official pinned SDK endpoint/field/stream tests |
| **INV-23** | No trained routing/attention changes or lossy quant changes without explicit model/quality mode | expert top-k/source quant, numeric quality tests |
| **INV-24** | Optional future training parameter changes do not mutate live inference checkpoints | synthetic ParameterVersion update with old session intact |
| **INV-25** | Zero network/cluster/service overhead in single-model in-process CLI | cold local `run` with no socket/discovery threads or per-token HTTP |

For each, capture an executable test identifier, exact model/driver or deterministic simulated fixture, expected outcome and retained failure artifacts. A simulation may establish a **protocol invariant** but not physical performance/safety of a GPU or network stack.

### ES-11.1 Counterexamples are first-class test cases

Deliberately attempt unsafe behavior:
- model parser accepts an unknown GGUF tensor block or incompatible tokenizer;
- recurrent state is written in place before a second domain Prepare fails;
- an old cluster peer completes a kernel after its state slot generation has been reassigned;
- 100 concurrent cold-load requests each start a model compile/load;
- a router's exact model is unavailable and a lower quant of another checkpoint is warm;
- a slow SSE client pins unbounded KV memory;
- TCP write returns but GPU DMAs still reference transfer staging;
- a relayed WAN connection advertises false high-bandwidth RDMA eligibility;
- a graph-only accelerator compiles but cannot snapshot private recurrent state;
- a hot alias/profile update changes rendered token history mid generation.

**Correct rejection and safe fallback often matter more than a benchmark win.**

---

## ES-12. End-to-end execution walkthroughs

### ES-12.1 Supported local model, zero config

```text
CLI run local-file.gguf
  -> validate source path and immutable artifact hash
  -> ModelDefinition and supported TaskDriver checked
  -> hardware probe and physical admission
  -> CPU baseline plus optional qualified GPU region compiled/warmed
  -> create TaskSession, StateRoot R0, canonical rendered prompt
  -> SIR-derived prefill and StepProgram on DeviceWorker
  -> state domains Prepare R1, coordinator PublishRoot(R1)
  -> CLI outputs only committed text
  -> next step/cancel and event-safe resource retire
```

No public server, background system service, remote model download or peer enrollment. A missing executable GPU kernel may invoke a valid portable path; an unknown semantic model must be rejected rather than producing garbage.

### ES-12.2 Multi-model API with concurrent physical residency

```text
POST /v1/chat/completions {"model":"coding",...}
  -> authenticate + validate versioned API schema
  -> alias "coding" revision 7 -> exact ArtifactKey and TaskKind
  -> Router picks equivalent warmed Replica B by state/cache affinity
  -> if cold: deduplicated resident model reservation/prepare
  -> same TaskCoordinator as local CLI executes the task
  -> PublishRoot and Chat SSE/usage/finish response

Simultaneously:
POST /v1/embeddings {"model":"embedding",...}
  -> different supported encoder model and TaskDriver
  -> ResourceArbiter checks combined memory/queue
  -> independent stage result, own typed vector output
```

Changing alias revision while a stream is in flight does not change that stream's checkpoint/quant/tokenizer. A cold giant model is allowed to wait without monopolizing the warm model's device queue. Unsupported encoder API receives typed refusal if no real reference-qualified encoder exists.

### ES-12.3 Mixed-machine layer pipeline

```text
Node A: TaskCoordinator, layers 0..k, their KV/SSM
Node B: authorized RemoteRegionWorker, layers k+1..n and their KV/SSM
Control: authenticated peer + PlacementEpoch and SessionEpoch

For each staged step:
  A sends bounded hidden activation, shape/position and expected root
  B validates source/quant/adapter and executes closed layer region
  B returns next activation + prepared B-layer state and Ready
  A validates A+B required state domains, PublishRoot once
  client receives committed output sequence
```

Node B's physical KV remains local to B across steps; the entire state is **not copied over the network each token**. A lost peer aborts prepared work and may replay last valid checkpoint; no second owner independently commits tokens.

### ES-12.4 Remote attention and independently located state

A compute-rich worker A needs attention state held on cache-rich worker B. Candidate 1 migrates a compatible complete snapshot once to A, then computes locally. Candidate 2 executes attention on B beside KV and returns compact query/result with provisional B state, while A executes FFN. Candidate 3 repeatedly reads remote KV on A, typically expensive on ordinary tunneled WAN. The placement solver quantifies all three. It does not choose B merely because B reports more free RAM, and it rejects math/state/permission-incompatible options.

### ES-12.5 Device graph and future media task

An image TaskDriver performs bounded denoising iteration over a registered model SemanticProgram. A graph-capable provider prepares a large closed denoiser stage with a shape guard and full private latent/timestep effects. The same TaskCoordinator/admission/DeviceWorker submits graph handles, observes Ready and publishes a completed valid image only under its declared output contract. A fake TPU/static fabric provider can test interfaces; it does not qualify real physical AOT support.

### ES-12.6 Faulted speculative verifier with slow client

An optimized region proposes tokens and provisional recurrent/KV/RNG states. GPU reports completion but one sparse-indexer state Prepare fails. Coordinator retains prior committed root and does **not** send proposals to the client; physical buffers are quarantined if device work may remain. Correct retry can use a portable region or replay. A slow SSE output consumer receives only previously committed chunks and bounded credits, not unbounded GPU queues.

---

## ES-13. Implementation and proof sequencing

**Do not implement 86 experiments, 71 recommendations or all accelerator backends before one model runs.** This specification remains one coherent system despite a large research/history archive.

### ES-13.1 First executable vertical slice

The smallest valuable path is:

```text
trusted local model artifact + exact tokenizer
  -> ModelDefinition / source reference
  -> one real TaskDriver (text)
  -> SemanticProgram with 1–2 effects
  -> legal native CPU region + simple GPU candidate
  -> executable command/lease/event proof
  -> TaskCoordinator, per-session prepared root publication
  -> committed terminal output
```

Use one Rust library plus CLI binary initially; modularize internally before splitting crates. Choose a small source-verified checkpoint whose exact operator and quant have available reference vectors. Don't obscure unsupported semantics with fake random logits. Test a CPU source reference before optimizing GPU kernels. A native GPU may be blocked by toolchain feasibility; record it separately and still complete CPU reference.

**Minimum first gates:** physical codegen feasibility; source tokenizer/tensor/quant vector; effect-aware SIR; fake async buffer/events; exact StateRoot Prepare/PublishRoot; one real model task output; forced fast-kernel fallback; compiler shape guard; local CLI with no network/server and source/quant integrity.

### ES-13.2 Then prove composability

Add, in order, without duplicating core:
- a second source model using already supported ops, then one genuinely new StateDomain/op;
- another kernel candidate with the same RegionContract and forced disable/fallback;
- a mock non-token encoder or denoiser TaskDriver using same workers/resources;
- a catalog with two immutable exact model aliases, one resident lifecycle and bounded admission;
- loopback `serve`/chat/models API mapping through the same engine; official SDK stream checks;
- concurrent load/idle eviction and equivalent replica load-balancing tests;
- fake two-node layer+own-state remote worker, then physical authorized peer only with user approval.

Expand real MoE/recurrent/indexer/source quant, attention/FFN and heterogeneous devices by measured benefit and availability. Add AOT and static dataflow/future gradient task seams only after the minimal runtime survives extension drills.

### ES-13.3 Existing stable project phase program

The **24 existing IDs remain authoritative** in [Implementation Roadmap](../.agents/plans/IMPLEMENTATION_ROADMAP.md), from ZG-P00 workspace through ZG-P23 extension proof. Supporting [Stage0 Gates](../.agents/plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md) and [Experiments](../.agents/plans/EXPERIMENT_PROGRAM.md) contain a large optional matrix. Every phase has an implementation/validation owner and a proof package.

The [Implementation Playbook](../.agents/plans/README.md) groups the stable phases into dependencies, concrete file/trait/test ownership and source-of-truth checks to prevent agents from implementing an isolated advanced feature before basic execution is correct.

### ES-13.4 Definition of Done per capability/phase

A capability is **not done** because a Markdown file or empty crate exists. Completion evidence includes:
1. exact code patch/commit or source hash and which modules were modified;
2. documented model/checkpoint/quant/tokenizer/driver/OS/provider artifact used;
3. actual runnable reference/task result and expected logs/tests (or truthful BLOCKED state);
4. independent semantic and numeric/quality verification where applicable;
5. state/buffer/cancellation/tenant/resource failure tests;
6. source model/param/peer/transport fidelity and runtime fallback;
7. profiling for performance-qualified changes, matched baseline and raw uncertainty;
8. docs/decision/status/roadmap/spec updates; source license/NOTICE as applicable;
9. no unrelated hidden adapter/server/allocator forks or new security privileges.

**The status label must reflect the weakest unproven gate**. A function may be semantically correct on CPU and remain UNSUPPORTED on NPU/TPU; a graph may compile but be unsafe for stateful speculation; a simulated peer may prove protocol while providing no physical speed evidence.

---

## ES-14. Acceptance and architectural sustainability

The primary long-term product promise is **low change radius**:

| Extension | Intended owned modifications | Unrelated parts that should stay unchanged |
|---|---|---|
| New checkpoint built from known ops | Artifact mapping, ModelDefinition and source vectors | HTTP, TaskCoordinator, DeviceBackend |
| Novel trained recurrent/attention operator | SemanticOp/ref, state codec, legal generic lowering | other model families, public API |
| Fast fused model/layer kernel | RegionExecutionProvider candidate, shape/numeric/effects proof | model loader, session root, service router |
| New GPU/NPU/AOT/dataflow target | device/backend provider, program lifecycle, safe event bridge | semantic model and TaskDriver |
| New quant/packing format | QuantCodec and numeric oracle, optionally derived artifact | source model semantics unless intentionally requantized |
| New AI TaskDriver | trusted stages, stream frontier, required semantic ops | other tasks and physical allocator |
| New authorized network peer/transport | NodeCapabilities/TransportProvider/StateBridge and topology test | model formulas and serving endpoints |
| New attention cache topology | PartitionAlgebra, StatePlacement/TransferPlan, cost tests | unrelated checkpoint adapters |
| New replica/cold model policy | coarse ModelRouter/ResidencyManager policy and tests | per-token device execution engine |
| New OpenAI-compatible endpoint | request/output schema adapter and pinned SDK tests | model/DeviceWorker math |
| Future optimizer/fine-tuning | GradientProgram/ParameterVersion/optimizer effects | active immutable inference session semantics |

An extension is a **design failure** if it requires a new model-specific API server, independent session-state publisher, duplicate resource arbiter, hidden model-name branches in generic device execution, different semantic runtime, or a broad mutable global plan. When extensions reveal a real missing shared capability, change the smallest central interface with an independent regression suite, not add another engine.

### ES-14.1 Architecture review before implementation

Review each proposed optimization against:
- **Correctness:** does it preserve exact trained model math and task/state effects?
- **Resource:** can it reserve and safely retire actual physical memory/events/links?
- **Hot path:** does it avoid unintended host/device sync, per-token abstraction work and stale code capture?
- **Fallback:** can the same model/task continue without the specialization?
- **Versioning:** what schemas/artifacts/bundle cache/state compatibility change?
- **Security:** does it introduce tool privileges, executable model code, remote data export or unsafe device state?
- **Benefit:** will realistic full task quality, latency/P95, throughput/memory/energy and source-specific hardware justify it?
- **Minimality:** can it be implemented through an existing provider/policy rather than a new crate, process or serialized IR?

### ES-14.2 Historical traceability and open decisions

The original user decisions, proposals and unresolved product questions remain in [Decision Register](../.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md). The [critical review](../.agents/prior-art/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md) retains rejected-design rationale, and the [research source atlas](../.agents/prior-art/RESEARCH_SOURCE_ATLAS.md) retains prior-art attribution. Superseded v2/v3 bodies remain in Git history. **The currently proposed Rust interfaces are not irreversible public types**, and future measured code may justify revisions. Frozen security, numerical and session guarantees require an explicit decision/test protocol before relaxation.

### ES-14.3 What makes the published documents usable independently?

A new implementing agent should be able to:
1. identify **one root** and latest architecture edition;
2. choose one bounded, dependency-valid phase rather than implement every possible device at once;
3. find the exact owner, input/output/state/effect, resource and security contracts;
4. see whether a requirement is USER, working recommendation or OPEN;
5. run the relevant reference and negative tests without this conversation;
6. report the result accurately, update plans/decision register and hand off;
7. reject a requested optimization that violates math/StateRoot/resource/auth even if a microbenchmark looks attractive.

The [Agent Implementation Playbook](../.agents/plans/README.md), [Traceability Matrix](../.agents/plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md) and [Document Index](README.md) implement these navigation and proof obligations.

---

## ES-15. References and formal source of truth

The [Whitepaper](WHITEPAPER.md) presents the rationale and research context for public review. Its [References](REFERENCES.md) are attributed prior art. The actual normative design is specified here and in the current active source-neutral contracts under `.agents/docs`, with [Master Plan](../.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md) for cross-domain integration, [Release Gates](../.agents/plans/RELEASE_ACCEPTANCE_GATES.md) for concrete acceptance and [Decision Register](../.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md) for exact user intent versus open policy.

**Document status: complete integrated design, unimplemented.** This is suitable as an implementation handoff and engineering design-review submission. Performance leadership, public API compatibility, physical accelerator breadth, distributed availability and safety certification remain **testable ambitions rather than achieved facts**.

### ES-15.1 Compact implementation glossary

| Term | Exact intended meaning |
|---|---|
| **ArtifactKey** | Versioned immutable checkpoint/tensor/quant/tokenizer/template/model-sidecar source identity; one change may invalidate state and model binding |
| **ModelDefinition** | Registered validated source-model recipe and semantic operator graph; not a checkpoint-specific HTTP server |
| **SemanticProgram / SIR** | Authoritative typed mathematical computation and explicit state effects, independent of device execution |
| **SemanticRegion / closed region** | Subgraph with declared external inputs/outputs/effects and numeric/state boundary; may be replaced by a specialized implementation |
| **RIR / KIR** | Optional *transient* region optimization and kernel/program-candidate views inside compilation |
| **CIR** | Typed asynchronous resource/timepoint/command dependencies carried inside a compiled ExecutableBundle, not a semantic session commit system |
| **ExecutableBundle** | Immutable prepared native/graph/fabric code handles plus shape guard, resource plan, fallback and device program provenance |
| **RegionExecutionProvider** | Qualified adapter that implements a closed semantic region on a kernel, captured graph, AOT program or static fabric under same ownership |
| **TaskDriver** | Trusted task-stage/loop/stream policy (language, encoder, audio, image/video); no implicit external tools |
| **TaskCoordinator** | Single logical writer per TaskSession/authorized shard, owns current committed StateRoot, attempts and ordered output |
| **StateRoot** | Versioned immutable manifest of all required local/remote domain versions at a common legal TaskFrontier |
| **PreparedDomainVersion** | Provisional candidate state with verified schema/frontier and required event readiness, not publicly committed |
| **BufferLease** | Generation-tagged physical allocation/access lifetime with event-backed retirement and resource admission |
| **ResourceArbiter** | Coarse global and per-node physical capacity/quota admission authority; device-local pools allocate hot buffers |
| **PlacementPlan** | Costed compute/parameter/live-state/immutable-cache assignment and TransferPlan bound to a topology/epoch |
| **StateShardRef** | Versioned authoritative remote/local mutable state allocation identity, owner, lease and schema for current root |
| **CacheLocationHint** | Revalidatable, possibly stale location advertisement for immutable prefix/model-derived data, never authority to publish live state |
| **RegisteredModel** | Verified immutable source/semantic identity available in catalog, not necessarily physically loaded |
| **ModelAlias / ModelProfile** | Versioned friendly name and allowed user settings bound to a RegisteredModel source/roles |
| **ResidentModel / Replica** | Actual physically admitted warmed model deployment; one deployment can itself be sharded across devices |
| **ModelRouter** | Coarse request-level exact model source and compatible replica selection; never a per-token second model engine |
| **ModeReceipt** | Truthful scoped record of actual source/numeric/shape/task/device/placement/fallback and evidence level |
| **TaskServiceAdapter** | Separate permissioned external model/API service integration, **not** native SIR-to-kernel/graph execution |
| **Qualify** | Demonstrate a specific model/task/quant/shape/device contract via tests and recorded evidence, not assume it from a capability string |

These names are **contract vocabulary, not frozen public Rust ABI**. A future code review may combine traits or rename internal structs if ownership, semantics, fallbacks and validation evidence remain intact. The strongest proof of simplicity is an executable vertical slice followed by successful *second-model, second-provider and non-token TaskDriver* extension drills.
