# ZeroGravity — exact continuation history and current open-work concordance

Date: 3 December 2026 (Asia/Singapore).
Source snapshot: `7318982eff7469d06c2e82dc6edee1401335463d`.

Read the [main recovery handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)
first, particularly §§0, 1, 9–14. This requested companion preserves the exact
intervening history and actual open-work source text, not a new acceptance ledger.
The live queue, owning plan and current source always outrank a copied marker.
The recovery's documentation update may close previously pending build work
shown in the source snapshot below; consult main handoff §0 and live plan.
No historical documents, original design or rejected trials are discarded.

## A. Beginning-to-current context and original design anchors

The [30 Nov main recovery](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
§§0–14 and appendices and its
[complete original history and open-work companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
preserve the original design from 10 Oct (reviewed v4.3 on 12 Oct), the complete
beginning-to-196f5e05 history, actual source/semantic/resource decisions,
accepted and failed numerical/physical experiments, owner scopes, and all
earlier specifications. The latter includes the exhaustive previous document
inventory, accepted chronology, open markers and inspection scope.
Read the original live specifications, not just historical descriptions.

The first reachable Git design commit is `be95424837deb7919adf34503db71d27d3ad3adb`.
There are 1,023 reachable commits through the previous accepted source
196f5e05, plus 46 exact commits through this recovered source (1,069 total).
The earlier companion and retained historical chain cover the first portion;
the exact Git delta in §B bridges the complete intervening history.
All original commit bytes and changed paths remain accessible in Git.
Useful read-only navigation: `git log --reverse --oneline 196f5e05..7318982e`,
`git show <full-sha>`, `git log -- <original-path>`.
Do not convert these historical identifiers into new runtime/source pins.

The original design sources and current authorities include:
- [AGENTS.md](../../AGENTS.md)
- [.agents/plans/README.md](../plans/README.md)
- [.agents/plans/TODO.md](../plans/TODO.md)
- [.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md)
- [.agents/plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md)
- [.agents/plans/IMPLEMENTATION_ROADMAP.md](../plans/IMPLEMENTATION_ROADMAP.md)
- [.agents/plans/FULL_IMPLEMENTATION_PLAN.md](../plans/FULL_IMPLEMENTATION_PLAN.md)
- [.agents/plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md)
- [.agents/plans/RELEASE_ACCEPTANCE_GATES.md](../plans/RELEASE_ACCEPTANCE_GATES.md)
- [.agents/plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md)
- [.agents/plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)
- [docs/ENGINEERING_SPECIFICATION.md](../../docs/ENGINEERING_SPECIFICATION.md)
- [docs/WHITEPAPER.md](../../docs/WHITEPAPER.md)
- [docs/DEVELOPMENT.md](../../docs/DEVELOPMENT.md)
- [docs/CLI.md](../../docs/CLI.md)

### Retained takeover history

The following packs and prompts preserve the actual prior phases, specifications, chronology, acceptance and unresolved work. Historical prompts are not current instructions.

- [.agents/docs/CURRENT_HANDOFF.md](CURRENT_HANDOFF.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
- [.agents/docs/NEXT_AGENT_2026-11-26_UX9C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md)
- [.agents/docs/NEXT_AGENT_2026-11-26_UX_P4B.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md)
- [.agents/docs/NEXT_AGENT_2026-11-27_OA4C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md)
- [.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md)
- [.agents/docs/NEXT_AGENT_2026-11-28_UX11D.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md)
- [.agents/docs/NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md](NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md)
- [.agents/docs/NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md)
- [.agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
- [.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)

## B. Exact chronological delta after 196f5e05

### e62d24d8 — docs: finalize native transfer recovery and comprehensive handoff

Commit: `e62d24d8e0d6d7a9b4f496f6fc187de2f630a107` · 2026-11-30T02:52:48Z.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat e62d24d8e0d6d7a9b4f496f6fc187de2f630a107`, `git show e62d24d8e0d6d7a9b4f496f6fc187de2f630a107`.

### 04afb525 — feat(cli): attach TUI and serialize UI ownership

Commit: `04afb5252588cc705a6fed59a06eabf06ceeae09` · 2026-11-30T04:29:51Z.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 04afb5252588cc705a6fed59a06eabf06ceeae09`, `git show 04afb5252588cc705a6fed59a06eabf06ceeae09`.

### d4b5b16c — feat(tui): manage attached models and cache

Commit: `d4b5b16c1e56bbe29cc86d5b298ebe518d56f0d1` · 2026-11-30T05:35:14Z.

~~~~~text
Project bounded host cache and read-only device observations through the
existing attached owner and cancellable joined cold reader. Reuse native
configured/cached loading and cache maintenance with fixed grants, host
policy, exact digests and retained operation results.

Invalidate stale selection-bound controls through typed shared action
completion. Preserve accepted management across observer exit and join
pending reads without client-local policy or cache discovery.

Add real PTY cache/lifetime checks and extend the existing authorized CPU
model lifecycle to both load routes. Record scoped validation and remaining
Discover/profile/transfer work in the owning plan.
~~~~~

Exact changed paths and source: `git show --stat d4b5b16c1e56bbe29cc86d5b298ebe518d56f0d1`, `git show d4b5b16c1e56bbe29cc86d5b298ebe518d56f0d1`.

### 21b0e6e0 — feat(tui): browse sources on the attached host

Commit: `21b0e6e062eb1d2901118bbcf04a0cfdd97b9e56` · 2026-11-30T17:31:02+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 21b0e6e062eb1d2901118bbcf04a0cfdd97b9e56`, `git show 21b0e6e062eb1d2901118bbcf04a0cfdd97b9e56`.

### af9d85e4 — feat(tui): edit attached host sources

Commit: `af9d85e4fce91cce5e3ac8bc6f9a76fec07b515e` · 2026-11-30T18:11:23+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat af9d85e4fce91cce5e3ac8bc6f9a76fec07b515e`, `git show af9d85e4fce91cce5e3ac8bc6f9a76fec07b515e`.

### c823d096 — feat(tui): control attached host transfers

Commit: `c823d0962c15f0760614d416dcbd68af52ce76b0` · 2026-11-30T18:54:33+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat c823d0962c15f0760614d416dcbd68af52ce76b0`, `git show c823d0962c15f0760614d416dcbd68af52ce76b0`.

### 21a4fd71 — feat(tui): acquire files on the attached host

Commit: `21a4fd71a771dcdf9fdc4ae3c6bdf8739dd9bf77` · 2026-11-30T19:38:32+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 21a4fd71a771dcdf9fdc4ae3c6bdf8739dd9bf77`, `git show 21a4fd71a771dcdf9fdc4ae3c6bdf8739dd9bf77`.

### 17b5a2f2 — feat(tui): manage named profiles on the host

Commit: `17b5a2f2b33d79fc842ea617bc965cfa0005c4b1` · 2026-11-30T20:11:43+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 17b5a2f2b33d79fc842ea617bc965cfa0005c4b1`, `git show 17b5a2f2b33d79fc842ea617bc965cfa0005c4b1`.

### 6168c765 — feat(sdk): run exact models on an attached host

Commit: `6168c7651e670b6ae83eb37fef4e3b40cb976d65` · 2026-11-30T20:48:57+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 6168c7651e670b6ae83eb37fef4e3b40cb976d65`, `git show 6168c7651e670b6ae83eb37fef4e3b40cb976d65`.

### bca810c8 — feat(sdk): collect attached foreground runs

Commit: `bca810c859ea7ac79023545a4bc9122dabe41c4b` · 2026-11-30T21:44:37+08:00.

~~~~~text
Keep cancellation separate from the original terminal outcome. Reserve\nthe host collector before admission and drive only result transport on\nthe client, even when its caller is not polling.
~~~~~

Exact changed paths and source: `git show --stat bca810c859ea7ac79023545a4bc9122dabe41c4b`, `git show bca810c859ea7ac79023545a4bc9122dabe41c4b`.

### 7fe22422 — feat(sdk): read host metadata across builds

Commit: `7fe2242297b1c611d85219773f70957156e0611d` · 2026-11-30T22:53:36+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 7fe2242297b1c611d85219773f70957156e0611d`, `git show 7fe2242297b1c611d85219773f70957156e0611d`.

### 85565b75 — feat(ui): run once with a host profile

Commit: `85565b75a7780362dbfb92ea77b01338a787380a` · 2026-11-30T23:33:07+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 85565b75a7780362dbfb92ea77b01338a787380a`, `git show 85565b75a7780362dbfb92ea77b01338a787380a`.

### 7d35f137 — build(cargo): trim dev debug info to line tables

Commit: `7d35f13706e50b6c3ab84c4a60fbc0a5fbd6578e` · 2026-11-30T23:34:42+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 7d35f13706e50b6c3ab84c4a60fbc0a5fbd6578e`, `git show 7d35f13706e50b6c3ab84c4a60fbc0a5fbd6578e`.

### e0387e0d — docs(ux): archive the UX-11D recovery handoff

Commit: `e0387e0d8d0076d327e10370624c74ccd0fcd3d0` · 2026-11-30T23:34:50+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat e0387e0d8d0076d327e10370624c74ccd0fcd3d0`, `git show e0387e0d8d0076d327e10370624c74ccd0fcd3d0`.

### 393897f1 — fix(cuda): explain unbound Cargo hosts on NixOS

Commit: `393897f138647fd1063457ed07a009c19286db48` · 2026-12-01T16:53:07+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 393897f138647fd1063457ed07a009c19286db48`, `git show 393897f138647fd1063457ed07a009c19286db48`.

### 3cfe2274 — feat(web): honor explicit listener addresses

Commit: `3cfe2274d4f9a532a3e10c955a9e4e99431f5c58` · 2026-12-01T17:32:37+08:00.

~~~~~text
Default to loopback:8080 and pass explicit port zero to the OS. Check
Host and Origin against the actual socket destination, not the wildcard.
~~~~~

Exact changed paths and source: `git show --stat 3cfe2274d4f9a532a3e10c955a9e4e99431f5c58`, `git show 3cfe2274d4f9a532a3e10c955a9e4e99431f5c58`.

### 90fc414a — feat(tui): simplify model discovery

Commit: `90fc414a06d93cee9eb84c7224abce3aab899aee` · 2026-12-01T19:14:17+08:00.

~~~~~text
Keep filter edits and Back local. Bind an explicit online search to the reviewed provider, and show observed repository facts before acquisition.
~~~~~

Exact changed paths and source: `git show --stat 90fc414a06d93cee9eb84c7224abce3aab899aee`, `git show 90fc414a06d93cee9eb84c7224abce3aab899aee`.

### 37b66ebc — fix(acquisition): parse GGUF splits by filename

Commit: `37b66ebcd15ff73f9fc39031baa2e51a25f013eb` · 2026-12-01T20:03:19+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 37b66ebcd15ff73f9fc39031baa2e51a25f013eb`, `git show 37b66ebcd15ff73f9fc39031baa2e51a25f013eb`.

### 67f8c4b3 — feat(acquisition): select GGUF variants by tag

Commit: `67f8c4b3c4269a51464a467d3914c0f914a5b053` · 2026-12-01T20:03:29+08:00.

~~~~~text
Use the original host resolver for preview and publication. Negotiate tag support without downgrading the selection or reusing stale consent.
~~~~~

Exact changed paths and source: `git show --stat 67f8c4b3c4269a51464a467d3914c0f914a5b053`, `git show 67f8c4b3c4269a51464a467d3914c0f914a5b053`.

### 8bd7444c — fix(serve): honor Pi text discovery and hints

Commit: `8bd7444c5b96b89e1a6a359efc5ff15f8e20b52f` · 2026-12-01T21:16:22+08:00.

~~~~~text
Keep digest IDs routable and publish observed names and token limits. Accept optional cache keys and no reasoning without enabling storage, tools, or reasoning controls.
~~~~~

Exact changed paths and source: `git show --stat 8bd7444c5b96b89e1a6a359efc5ff15f8e20b52f`, `git show 8bd7444c5b96b89e1a6a359efc5ff15f8e20b52f`.

### b93d3185 — feat(tui): put Start and Stop on the Serve pane

Commit: `b93d3185310eebc46e1ba148ba3c55754182ce63` · 2026-12-01T21:18:10+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat b93d3185310eebc46e1ba148ba3c55754182ce63`, `git show b93d3185310eebc46e1ba148ba3c55754182ce63`.

### 5590a59c — fix(serve): check cache hint extent directly

Commit: `5590a59cb95d5087d81bb1f8b7f5b547c21d92b6` · 2026-12-01T21:31:05+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat 5590a59cb95d5087d81bb1f8b7f5b547c21d92b6`, `git show 5590a59cb95d5087d81bb1f8b7f5b547c21d92b6`.

### a9b34629 — feat(acquisition): restore official Qwen 0.8B pulls

Commit: `a9b34629905cfad52a20826e7acdb2a1d4e0dda8` · 2026-12-01T21:38:27+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat a9b34629905cfad52a20826e7acdb2a1d4e0dda8`, `git show a9b34629905cfad52a20826e7acdb2a1d4e0dda8`.

### ca7e6ef8 — feat(discover): offer model downloads on repository rows

Commit: `ca7e6ef81735d47d2fc06940655dc6dbdab28344` · 2026-12-01T22:59:08+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat ca7e6ef81735d47d2fc06940655dc6dbdab28344`, `git show ca7e6ef81735d47d2fc06940655dc6dbdab28344`.

### c728872b — docs(serve): explain stale Pi model entries

Commit: `c728872b8cbb64127b12968faa91b923ac8240bf` · 2026-12-01T22:59:16+08:00.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat c728872b8cbb64127b12968faa91b923ac8240bf`, `git show c728872b8cbb64127b12968faa91b923ac8240bf`.

### ec2ca7ee — fix(tui): route model startup diagnostics through operational logs

Commit: `ec2ca7ee9e22bf336785cca634816fee145b0072` · 2026-12-01T15:53:44Z.

~~~~~text
Share runtime and service log ownership across cold model loading and pipelines. Retain smart-config choices in the Models log history and explicit sinks without writing to the terminal. Return worker retirement diagnostics to the caller and keep interactive log flush failures off stderr.

Regression coverage checks uncaptured process streams, runtime/service sink isolation, and TUI log filtering.
~~~~~

Exact changed paths and source: `git show --stat ec2ca7ee9e22bf336785cca634816fee145b0072`, `git show ec2ca7ee9e22bf336785cca634816fee145b0072`.

### fa23ca80 — fix(serve): honor explicit network inference listener bindings

Commit: `fa23ca803c74881ff7f5df2f7660003b0359aebc` · 2026-12-01T23:52:59Z.

~~~~~text
Keep loopback defaults while permitting numeric IPv4 and IPv6 binds across SDK, CLI, TUI, Web and authorized native controls. Preserve host-selected inference authentication, local-only diagnostic details, exact listener ownership and exposure advisories. Update frontend bundle, docs and regression coverage.

Validated isolated serving, SDK and CLI tests, attached cached-model wildcard authentication and lifecycle, Web unit tests and strict focused Clippy. Also resolve the previous smart-config test lint.
~~~~~

Exact changed paths and source: `git show --stat fa23ca803c74881ff7f5df2f7660003b0359aebc`, `git show fa23ca803c74881ff7f5df2f7660003b0359aebc`.

### e3d5b4b9 — feat(runtime): discover Linux GPU SDKs and define GNU release builds

Commit: `e3d5b4b9abf329ec37723da5321596465671959b` · 2026-12-02T00:33:38Z.

~~~~~text
Resolve standard SDK roots and active Nix profile closures into an immutable launch environment, preserving explicit overrides and split SDK families. Bootstrap native CLI before backend initialization; expose discovery to SDK child-process hosts and report named loader probes. Support split CUDA headers and explicit HIP includes. Define GNU Linux release artifacts with a glibc 2.36 ABI gate; distinguish optional static CPU artifacts.

Validated production full-feature cargo check and strict Clippy, three resolver tests, CPU doctor integration, Nix parse/style, and shell checks. Physical backend startup and GNU release runners remain unqualified; all-target Clippy encounters a pre-existing registration test lint.
~~~~~

Exact changed paths and source: `git show --stat e3d5b4b9abf329ec37723da5321596465671959b`, `git show e3d5b4b9abf329ec37723da5321596465671959b`.

### d77d45d5 — feat(runtime): resolve GPU libraries directly in embedded SDK

Commit: `d77d45d59b408fb402674d408db1367405f0b22f` · 2026-12-02T01:06:49Z.

~~~~~text
Share immutable runtime discovery between native binding loaders and the SDK, preserve underlying loader errors, and remove CLI process re-execution. Patch the existing pinned open-source bindings locally, retaining upstream license notices and source provenance.
~~~~~

Exact changed paths and source: `git show --stat d77d45d59b408fb402674d408db1367405f0b22f`, `git show d77d45d59b408fb402674d408db1367405f0b22f`.

### e2ee3a3f — test(nix): verify native GPU runtime closure without a development shell

Commit: `e2ee3a3fb9bda4513448cb5c31bbb510991587ba` · 2026-12-02T02:03:24Z.

~~~~~text
Check both the installed launcher and underlying ELF against the exact packaged SDK manifest; require native compiler and math libraries to load without assuming physical hardware. Include the shared platform crate in source-integrity and dependency-source verification. Document the direct-discovery and ABI distinction.

Realized native package d77d45d5, verified both launcher and raw ELF without GPU environment, and ran native-runtime and source-integrity flake checks successfully.
~~~~~

Exact changed paths and source: `git show --stat e2ee3a3fb9bda4513448cb5c31bbb510991587ba`, `git show e2ee3a3fb9bda4513448cb5c31bbb510991587ba`.

### ec7f65b2 — docs(runtime): record native package and physical ROCm validation

Commit: `ec7f65b25da46569a21845816aaf5804c265918e` · 2026-12-02T03:15:27Z.

~~~~~text
Document the hardware-free flake checks and bounded isolated physical smoke command. Record exact d77d45d5 native package / e2ee3a3f gate recovery and successful X2 ordinary and native numerical inference without SDK environment overrides; distinguish remaining qualification.
~~~~~

Exact changed paths and source: `git show --stat ec7f65b25da46569a21845816aaf5804c265918e`, `git show ec7f65b25da46569a21845816aaf5804c265918e`.

### 9ec020c0 — fix(release): validate cold startup and select Linux ABI explicitly

Commit: `9ec020c035789f67050d462e8025237ac4f61416` · 2026-12-02T03:37:50Z.

~~~~~text
Retain GNU as the default Linux asset and expose explicit CPU-only musl selection without silent downgrade. Check compiled backends, exact workspace version and cold CPU availability before materializing GNU release assets. Exercise valid installs, checksum/version refusals and unavailable/unstartable GNU behavior. Record physical CUDA startup and resource retirement from the verified native Nix package.

Validated physical CUDA Qwen3.5-0.8B, SDK-free cold startup with isolated GPU directories masked, local installer fixtures and shell/Nix formatting. Actual Debian GNU ABI builds remain unqualified.
~~~~~

Exact changed paths and source: `git show --stat 9ec020c035789f67050d462e8025237ac4f61416`, `git show 9ec020c035789f67050d462e8025237ac4f61416`.

### 0fe7aa5e — fix(checks): remove runtime diagnostics and registration lint regressions

Commit: `0fe7aa5ebca761d7242ef3c0661bc445154148f0` · 2026-12-02T03:40:01Z.

~~~~~text
Remove a redundant borrow after process-scoped discovery and simplify a single invalid paged-policy test case without changing its assertions. Full-feature CLI and facade all-target Clippy, embedded loader integration (2 tests), and the CUDA registration regression passed. The assembled workspace gate stopped at the corrected CLI lint; a complete rerun remains pending.
~~~~~

Exact changed paths and source: `git show --stat 0fe7aa5ebca761d7242ef3c0661bc445154148f0`, `git show 0fe7aa5ebca761d7242ef3c0661bc445154148f0`.

### 83a39f9d — fix(checks): preserve full coverage with resumable validation phases

Commit: `83a39f9d9d4b950e989ae407a2e1b9c95c716f73` · 2026-12-02T04:05:28Z.

~~~~~text
Correct the inference endpoint feature guard for Web-only builds. Preserve the existing default validation command sequence, with explicit named phases, per-phase success, failure propagation and loopback safety. Document bounded resumption and verified recovery evidence.

The original isolated gate completed 145 Rust suites (1632 passed, 0 failed, 70 ignored), stopping at the corrected Web-only Clippy lint. Strict Clippy passed Web-only, Web/native, TUI-only and serve-only; actual source and SDK phases passed. Four dispatcher tests and old/new Linux/macOS invocation equivalence passed. Remaining phases and actual GNU release qualification remain open.
~~~~~

Exact changed paths and source: `git show --stat 83a39f9d9d4b950e989ae407a2e1b9c95c716f73`, `git show 83a39f9d9d4b950e989ae407a2e1b9c95c716f73`.

### a2fb41d0 — docs(agents): prioritize reusable efficient Rust primitives and cohesive validation

Commit: `a2fb41d0b73e1fe83783fbfd7e55223fbf480d9e` · 2026-12-02T04:38:33Z.

~~~~~text
Record the user direction on simplicity, composition, zero-cost abstractions and targeted hot-path performance. Keep validation behavior-oriented and reuse meaningful tests; phase selection exists only to recover bounded execution.
~~~~~

Exact changed paths and source: `git show --stat a2fb41d0b73e1fe83783fbfd7e55223fbf480d9e`, `git show a2fb41d0b73e1fe83783fbfd7e55223fbf480d9e`.

### e11f5b00 — docs(runtime): consolidate completed workspace and host discovery validation

Commit: `e11f5b00709001025b67500030f2e10530237991` · 2026-12-02T06:35:23Z.

~~~~~text
Complete the remaining acquisition, portable release and tooling checks; record the actual raw Cargo active-profile CUDA inference and report the independent ROCm glibc incompatibility. Replace the obsolete partial-gate checklist with concise current validation scope.
~~~~~

Exact changed paths and source: `git show --stat e11f5b00709001025b67500030f2e10530237991`, `git show e11f5b00709001025b67500030f2e10530237991`.

### 71253da5 — docs(release): record qualified x86-64 GNU distribution build

Commit: `71253da54d6abc85d709b744df112cbea43180fe` · 2026-12-02T07:07:13Z.

~~~~~text
Build the unchanged release script against the official Rust 1.95 Bookworm image (amd64 manifest sha256:4c2fd73ef19c5ef9d54bee03b06b2839a392604fbfcd578ed948b71b37c1d7fb) in a private root with locked offline Cargo inputs. Optimized artifact passed interpreter, glibc, dynamic dependency, cold startup, checksum and installer checks. Actual required GLIBC_2.35, GCC_4.2.0, no build-local RPATH or mandatory GPU SDK dependency. Retain Debian 12 baseline; ARM64 GNU and physical GNU GPU execution remain open. No source build logic or host trust settings changed.
~~~~~

Exact changed paths and source: `git show --stat 71253da54d6abc85d709b744df112cbea43180fe`, `git show 71253da54d6abc85d709b744df112cbea43180fe`.

### be286d5c — build(release): expand platform GPU features and native validation

Commit: `be286d5cd7d3dbb432236fc21479e93767334632` · 2026-12-02T08:20:05Z.

Original commit has a subject only; use its actual diff for exact behavior.

Exact changed paths and source: `git show --stat be286d5cd7d3dbb432236fc21479e93767334632`, `git show be286d5cd7d3dbb432236fc21479e93767334632`.

### f210cce6 — fix(gpu): preserve native ABI and source-route platform boundaries

Commit: `f210cce6b6c732f9e04d24b156677ee0e301bff2` · 2026-12-02T09:45:43Z.

~~~~~text
Guard the Linux-only captured Qwen CUDA diagnostic route on other targets. Preserve raw CUDA PCI and HIP code-object bytes across signed and unsigned C-char ABIs, without a temporary PCI allocation.

Both GPU-enabled Windows distributions built after the route fix, and both macOS Vulkan distributions built at the preceding boundary; all four formats and checksums verified. Full-feature Linux x86-64 and ARM64 compilation checks passed after the FFI fixes. Native target startup, final combined cross realization and Debian ARM64 ABI qualification remain open.
~~~~~

Exact changed paths and source: `git show --stat f210cce6b6c732f9e04d24b156677ee0e301bff2`, `git show f210cce6b6c732f9e04d24b156677ee0e301bff2`.

### 59588afd — fix(release): verify executable architectures and ARM64 GNU ABI

Commit: `59588afd209ccf1c72848d149e2b0a6ebd4f40c1` · 2026-12-02T10:31:36Z.

~~~~~text
Check real ELF, PE and Mach-O architecture in the common cold startup validator, preventing an emulated wrong-architecture artifact from passing a matching native runner. Verified all six existing cross-artifact headers and native GNU/musl x86-64 startup.

Full-feature optimized ARM64 GNU cross build against Rust 1.95 Bookworm ARM64 sysroot (official manifest sha256:8e45ae5b178fa788bbbd818b42a1f93a6e2c03e7144badd5e0a37087537177e1) passed standard interpreter, GLIBC_2.34, no RPATH or vendor GPU imports, version/help/doctor in isolated Bookworm under QEMU, and checksum. Nix ARM64 GNU and static musl emulated startup, Windows x86-64 Wine startup also passed. Final combined exact-source realization and native target qualification remain open.
~~~~~

Exact changed paths and source: `git show --stat 59588afd209ccf1c72848d149e2b0a6ebd4f40c1`, `git show 59588afd209ccf1c72848d149e2b0a6ebd4f40c1`.

### ae5996d5 — build(release): distribute cross builds across target runners

Commit: `ae5996d59b4e3a9533bdf76841e368b93d197178` · 2026-12-02T10:41:02Z.

~~~~~text
Use existing per-target Nix distributions and one shared version/platform metadata output to bound hosted-runner build closure and scratch space. Native tests download their exact target artifact; the existing all-eight-assets publication gate and local release-all remain intact. Workflow lint and metadata realization passed; checked representative target derivation identities remain unchanged.
~~~~~

Exact changed paths and source: `git show --stat ae5996d59b4e3a9533bdf76841e368b93d197178`, `git show ae5996d59b4e3a9533bdf76841e368b93d197178`.

### f080a156 — docs(release): close local eight-artifact build validation

Commit: `f080a1560177158ef1507286f9b2aa6e8ee53197` · 2026-12-02T11:00:05Z.

~~~~~text
Record the complete same-source cross aggregate and GNU distribution realization, eight verified binary headers/checksums, refreshed Linux and emulated Windows startup, and stubbed publication checks. Native GitHub runner execution remains open.
~~~~~

Exact changed paths and source: `git show --stat f080a1560177158ef1507286f9b2aa6e8ee53197`, `git show f080a1560177158ef1507286f9b2aa6e8ee53197`.

### 3dca80ae — feat(release): enable shared product facilities in static musl builds

Commit: `3dca80ae3de863926999478dc93bfd55f68efe6b` · 2026-12-02T12:53:06Z.

~~~~~text
Separate product features from model and backend selection. Both static musl architectures now enable acquisition, serving, native control, MCP, TUI and Web using the existing shared owners. Retain no mandatory GPU dependencies and exclude HIP on Windows ARM64 per user direction. Preserve Gemma 4 expansion as the last planned batch.

Optimized x86-64 and ARM64 musl distributions passed static linkage and checksums, cold startup, cache listing, acquisition preview, native daemon joined shutdown and MCP stdio (ARM64 via QEMU). Actual x86-64 CPU GGUF inference and HTTP chat completion with the existing authorized model passed and joined shutdown. Original Qwen Safetensors CPU CLI correctly refused. No new dependencies or model fetch. Desktop portability, optional CUDA provider separation, dynamic musl Vulkan and final Gemma 4 work remain open; run the assembled workspace gate after the adjacent implementation batches.
~~~~~

Exact changed paths and source: `git show --stat 3dca80ae3de863926999478dc93bfd55f68efe6b`, `git show 3dca80ae3de863926999478dc93bfd55f68efe6b`.

### a1effdd9 — feat(platform): share desktop host admission and foreground cancellation

Commit: `a1effdd99fafe5a0d9e453b9aa89df9f8a6a3208` · 2026-12-02T13:32:49Z.

~~~~~text
Reuse existing CPU serving and interactive owners with native desktop memory and cancellation primitives. Enable serving in desktop release profiles without changing backend selection. Linux regressions and strict Clippy passed, core checked on four desktop targets, both macOS release artifacts built, Windows x86-64 CPU-serving checked. Full Windows builds interrupted at turn boundary; ad hoc debug linker lacked pthread search path. Native execution, cache and transport portability remain open.
~~~~~

Exact changed paths and source: `git show --stat a1effdd99fafe5a0d9e453b9aa89df9f8a6a3208`, `git show a1effdd99fafe5a0d9e453b9aa89df9f8a6a3208`.

### 364fb3d0 — feat(artifacts): share POSIX cache ownership with Darwin filesystem primitives

Commit: `364fb3d0589bd96be309a2e91f01ec7a1db46eab` · 2026-12-02T14:42:39Z.

~~~~~text
Reuse the artifact cache and acquisition owners on macOS. Preserve handle-relative traversal, native atomic publication, inode binding and Linux mount checks; add Darwin filesystem identity, metadata-only import handles, ownership and ACL admission. Restrict the initial unqualified Darwin cache scope to local case-sensitive volumes and ASCII cache paths; default desktop cache and acquisition activation remains open.

Linux artifact/acquisition regressions and strict Clippy passed. Both macOS architectures cross-checked and linked the artifact unit-test harness; current desktop CPU-serving CLI with acquisition selected checked on both architectures. Native macOS filesystem execution and ordinary case-insensitive namespace support remain open. No desktop release feature expansion, dependency upgrades, or model acquisition.
~~~~~

Exact changed paths and source: `git show --stat 364fb3d0589bd96be309a2e91f01ec7a1db46eab`, `git show 364fb3d0589bd96be309a2e91f01ec7a1db46eab`.

### 7318982e — feat(cache): preserve exact artifact names on APFS and enable macOS acquisition

Commit: `7318982eff7469d06c2e82dc6edee1401335463d` · 2026-12-02T15:16:31Z.

~~~~~text
Use native directory-entry spelling rather than case folding or Unicode normalization; share POSIX cache owners, verify existing name bindings before mutation, preserve atomic no-replace/exchange and Linux direct syscall path. Local APFS with ownership enforced and no extended ACL remains required. Broaden portable cache/acquisition consumers without enabling Linux-only GPU routes or native transport. Both Mac release profiles select acquisition; the existing native release validator exercises local publication and alias refusal.

Linux artifact/CLI regressions, strict Clippy, full CLI compilation, architecture and release lint passed. Both Mac CPU/acquisition CLI checks and artifact test linking passed. Actual static musl cache smoke passed. Optimized Mac rebuild interrupted for user turn budget; native Mac runtime qualification remains open. Windows cache/transport and pending Windows release builds remain open.
~~~~~

Exact changed paths and source: `git show --stat 7318982eff7469d06c2e82dc6edee1401335463d`, `git show 7318982eff7469d06c2e82dc6edee1401335463d`.

## C. Current document inventory and ownership

All tracked Markdown files under .agents/docs, .agents/plans and docs at the
source snapshot are linked here, including retained historical packs and
archives. This is a navigation inventory, not a requirement to reread every
historical experiment before a small implementation. Read the current
owning plan in full and expand original specs when they govern the work.
The live [AGENTS.md](../../AGENTS.md) remains authoritative.

### Complete source document index

#### .agents/docs/

- [.agents/docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md)
- [.agents/docs/ASYNC_RESOURCE_COMMAND_IR.md](ASYNC_RESOURCE_COMMAND_IR.md)
- [.agents/docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md](COMPOSITION_AND_EXTENSION_CONTRACTS.md)
- [.agents/docs/COST_MODEL_AND_AUTOTUNING.md](COST_MODEL_AND_AUTOTUNING.md)
- [.agents/docs/CURRENT_BASELINE.md](CURRENT_BASELINE.md)
- [.agents/docs/CURRENT_HANDOFF.md](CURRENT_HANDOFF.md)
- [.agents/docs/DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md)
- [.agents/docs/DEVICE_KERNEL_AND_CODEGEN.md](DEVICE_KERNEL_AND_CODEGEN.md)
- [.agents/docs/DISTRIBUTED_PARALLELISM.md](DISTRIBUTED_PARALLELISM.md)
- [.agents/docs/DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md)
- [.agents/docs/ENGINE_CORE_EXECUTION_AND_PROTOCOL.md](ENGINE_CORE_EXECUTION_AND_PROTOCOL.md)
- [.agents/docs/EXAMPLE_EXECUTION_TRACES.md](EXAMPLE_EXECUTION_TRACES.md)
- [.agents/docs/EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md)
- [.agents/docs/FORMATS_QUANTIZATION_AND_LOADING.md](FORMATS_QUANTIZATION_AND_LOADING.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
- [.agents/docs/GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md)
- [.agents/docs/HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md)
- [.agents/docs/INVARIANTS_AND_FAILURE_SEMANTICS.md](INVARIANTS_AND_FAILURE_SEMANTICS.md)
- [.agents/docs/JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md)
- [.agents/docs/LINUX_DEV_NODE_SELECTORS_2026-10-25.md](LINUX_DEV_NODE_SELECTORS_2026-10-25.md)
- [.agents/docs/MEMORY_RESIDENCY_AND_IO.md](MEMORY_RESIDENCY_AND_IO.md)
- [.agents/docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md)
- [.agents/docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md)
- [.agents/docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md](MODEL_SEMANTICS_AND_COMPATIBILITY.md)
- [.agents/docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md)
- [.agents/docs/NEXT_AGENT_2026-11-26_UX9C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md)
- [.agents/docs/NEXT_AGENT_2026-11-26_UX_P4B.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md)
- [.agents/docs/NEXT_AGENT_2026-11-27_OA4C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md)
- [.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md)
- [.agents/docs/NEXT_AGENT_2026-11-28_UX11D.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md)
- [.agents/docs/NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md](NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md)
- [.agents/docs/NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md)
- [.agents/docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)
- [.agents/docs/NUMERICS_QUALITY_AND_BENCHMARKS.md](NUMERICS_QUALITY_AND_BENCHMARKS.md)
- [.agents/docs/OPERATOR_AND_FUSION_CATALOG.md](OPERATOR_AND_FUSION_CATALOG.md)
- [.agents/docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md](PERFORMANCE_HYPOTHESES_AND_RISKS.md)
- [.agents/docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)
- [.agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
- [.agents/docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)
- [.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)
- [.agents/docs/RUNTIME_SERVING_AND_UX.md](RUNTIME_SERVING_AND_UX.md)
- [.agents/docs/RUST_WORKSPACE_AND_ENGINEERING.md](RUST_WORKSPACE_AND_ENGINEERING.md)
- [.agents/docs/SCHEDULER_BATCHING_AND_SPECULATION.md](SCHEDULER_BATCHING_AND_SPECULATION.md)
- [.agents/docs/SECURITY_AND_RELIABILITY.md](SECURITY_AND_RELIABILITY.md)
- [.agents/docs/SEMANTIC_IR_AND_COMPILER.md](SEMANTIC_IR_AND_COMPILER.md)
- [.agents/docs/STATE_CACHE_AND_TRANSACTIONS.md](STATE_CACHE_AND_TRANSACTIONS.md)
- [.agents/docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md)
- [.agents/docs/TERMINOLOGY.md](TERMINOLOGY.md)
- [.agents/docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md)
- [.agents/docs/UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md)
- [.agents/docs/UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md)
- [.agents/docs/VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md)
- [.agents/docs/VISION_SCOPE_AND_PRINCIPLES.md](VISION_SCOPE_AND_PRINCIPLES.md)
- [.agents/docs/ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md)

#### .agents/plans/

- [.agents/plans/CURRENT_STATUS_AND_TRACKING.md](../plans/CURRENT_STATUS_AND_TRACKING.md)
- [.agents/plans/EXPERIMENT_PROGRAM.md](../plans/EXPERIMENT_PROGRAM.md)
- [.agents/plans/FULL_IMPLEMENTATION_PLAN.md](../plans/FULL_IMPLEMENTATION_PLAN.md)
- [.agents/plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)
- [.agents/plans/IMPLEMENTATION_ROADMAP.md](../plans/IMPLEMENTATION_ROADMAP.md)
- [.agents/plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md)
- [.agents/plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md)
- [.agents/plans/README.md](../plans/README.md)
- [.agents/plans/RELEASE_ACCEPTANCE_GATES.md](../plans/RELEASE_ACCEPTANCE_GATES.md)
- [.agents/plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md)
- [.agents/plans/TODO.md](../plans/TODO.md)
- [.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md)
- [.agents/plans/cli-device-routing/README.md](../plans/cli-device-routing/README.md)
- [.agents/plans/cli-device-routing/TODO.md](../plans/cli-device-routing/TODO.md)
- [.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)
- [.agents/plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md)
- [.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)
- [.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md](../plans/cpu-gpu-optimization/BACKEND_PARITY.md)
- [.agents/plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md](../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
- [.agents/plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md)
- [.agents/plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md)
- [.agents/plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md](../plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md)
- [.agents/plans/cpu-gpu-optimization/TODO.md](../plans/cpu-gpu-optimization/TODO.md)
- [.agents/plans/distributed-execution/TODO.md](../plans/distributed-execution/TODO.md)
- [.agents/plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md)
- [.agents/plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md](../plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md)
- [.agents/plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md](../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md)
- [.agents/plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md)
- [.agents/plans/fabric-vnext-transition/HANDOFF.md](../plans/fabric-vnext-transition/HANDOFF.md)
- [.agents/plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md](../plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md)
- [.agents/plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md](../plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md)
- [.agents/plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md](../plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md)
- [.agents/plans/fabric-vnext-transition/README.md](../plans/fabric-vnext-transition/README.md)
- [.agents/plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md)
- [.agents/plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md](../plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md)
- [.agents/plans/fabric-vnext-transition/TODO.md](../plans/fabric-vnext-transition/TODO.md)
- [.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md)
- [.agents/plans/fabric-vnext/HANDOFF.md](../plans/fabric-vnext/HANDOFF.md)
- [.agents/plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md)
- [.agents/plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)
- [.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)
- [.agents/plans/fabric-vnext/README.md](../plans/fabric-vnext/README.md)
- [.agents/plans/fabric-vnext/TODO.md](../plans/fabric-vnext/TODO.md)
- [.agents/plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)
- [.agents/plans/memory-and-streaming/README.md](../plans/memory-and-streaming/README.md)
- [.agents/plans/memory-and-streaming/TODO.md](../plans/memory-and-streaming/TODO.md)
- [.agents/plans/model-acquisition/README.md](../plans/model-acquisition/README.md)
- [.agents/plans/model-acquisition/TODO.md](../plans/model-acquisition/TODO.md)
- [.agents/plans/model-execution/README.md](../plans/model-execution/README.md)
- [.agents/plans/model-execution/TODO.md](../plans/model-execution/TODO.md)
- [.agents/archive/2026-q4/plans/populated-hip-serving/TODO.md](../archive/2026-q4/plans/populated-hip-serving/TODO.md)
- [.agents/plans/multimodal/TODO.md](../plans/multimodal/TODO.md)
- [.agents/plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md)
- [.agents/plans/numerics-and-context/CORRECTNESS_POLICY.md](../plans/numerics-and-context/CORRECTNESS_POLICY.md)
- [.agents/plans/numerics-and-context/TODO.md](../plans/numerics-and-context/TODO.md)
- [.agents/plans/pipeline-composition/FORMATS.md](../plans/pipeline-composition/FORMATS.md)
- [.agents/plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)
- [.agents/plans/pipeline-composition/README.md](../plans/pipeline-composition/README.md)
- [.agents/plans/pipeline-composition/REGIONS_AND_PROFILES.md](../plans/pipeline-composition/REGIONS_AND_PROFILES.md)
- [.agents/plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md)
- [.agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md)
- [.agents/plans/pipeline-composition/TODO.md](../plans/pipeline-composition/TODO.md)
- [.agents/plans/platform-and-release/TODO.md](../plans/platform-and-release/TODO.md)
- [.agents/plans/programmable-service/API_AND_PROTOCOLS.md](../plans/programmable-service/API_AND_PROTOCOLS.md)
- [.agents/plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)
- [.agents/plans/programmable-service/IMPLEMENTATION_PHASES.md](../plans/programmable-service/IMPLEMENTATION_PHASES.md)
- [.agents/plans/programmable-service/README.md](../plans/programmable-service/README.md)
- [.agents/plans/programmable-service/README_PROPOSAL.md](../plans/programmable-service/README_PROPOSAL.md)
- [.agents/plans/programmable-service/TODO.md](../plans/programmable-service/TODO.md)
- [.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)
- [.agents/plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md)
- [.agents/plans/serving-and-speculation/FUSED_GPU_BATCHING.md](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md)
- [.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md)
- [.agents/plans/serving-and-speculation/README.md](../plans/serving-and-speculation/README.md)
- [.agents/plans/serving-and-speculation/TODO.md](../plans/serving-and-speculation/TODO.md)

#### docs/

- [docs/CLI.md](../../docs/CLI.md)
- [docs/DEVELOPMENT.md](../../docs/DEVELOPMENT.md)
- [docs/ENGINEERING_SPECIFICATION.md](../../docs/ENGINEERING_SPECIFICATION.md)
- [docs/OPENAI.md](../../docs/OPENAI.md)
- [docs/PUBLICATION_AND_REVIEW_CHECKLIST.md](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md)
- [docs/README.md](../../docs/README.md)
- [docs/REFERENCES.md](../../docs/REFERENCES.md)
- [docs/WHITEPAPER.md](../../docs/WHITEPAPER.md)
- [docs/screenshots/README.md](../../docs/screenshots/README.md)

## D. Exact live queue and owning-plan open work at source snapshot

The active user-priority item is platform-and-release. Other active and
icebox items are preserved, not cancelled or promoted by this handoff.
The earlier queue narrative remains historical context; current user
direction controls the selected next unit. The blocks below are verbatim
source snapshots, including explanatory continuation lines and historical
notes. Check the live source and heading before working. A checked item
inside an open block may record a completed subpart, not a whole-plan exit.

### Queue — Active / Icebox

[.agents/plans/TODO.md](../plans/TODO.md)

~~~~~text
## Active

- [ ] P1 programmable-service — @pvl — PS-F1/F2/F3 bounded common foundation accepted: native CPU host-text live registration, retained serial composition, generation-guarded task activation and durable publication, plus authenticated CPU-region/checkpoint contracts. SDK-hosted MCP now projects native authoring, supported model/source/listener/settings/cache management, bounded Service-owned inference, explicit pinned acquisition preview/pull, authorized MCP resource views and bounded native control-ring subscriptions with fixed grants, exact schemas and bounded joined stdio/private loopback HTTP transports. HTTP uses an explicit endpoint bearer and preserves accepted native work across disconnects. Native attachment projects existing queries/commands and bounded original-ring SSE over private authenticated Unix HTTP, with original live identity, portable inspection/download metadata, caller-owned cursor/gap streams and retained operations across reconnect. Typed ControlClient and attached MCP share the same owned boundary with pinned grants and joined handlers. Foreground daemon and MCP stdio now reserve endpoint ownership before Service creation, preserve explicit connect/embedded modes and join cleanup while retaining the original lock; attach-or-embed refuses auth/version/busy/live-owner failures. Owned foreground streams now project original receipts with exact acceptance, reliable bounded output and cancellation on owner loss. Explicit Web attachment now projects live loaded-owner facts, configured/cached-selector load and load-and-run under fixed host policy, foreground invoke, exact unload and fixed-host allowlisted settings through the existing Web/action presentation, native grants and observer-only cleanup. Attached Models pages fixed-host cache metadata, loads exact observed digests and projects explicit native inspect/verify/alias/reclamation; Devices exposes original read-only host observations with portable bounded results. Attached Discover now exposes fixed-host source/catalog metadata and original local/curated/explicitly online browsing with bounded pages, private-path filtering and retained operation ownership. Attached source management reuses original read/replace operations with staged browser edits, hidden local-root preservation and exact observed-document conflicts. Explicit repository-file inspection now projects original pinned metadata with exact sizes, payload holds, bounded retained ownership and read-only browser controls. Attached Transfers now pages original cold partial records with duplicate-preserving positions, exact byte strings, independent cache/partial cursors and safe partial-only failures; no transfer or acquisition authority is inferred. Attached Profiles now pages trusted named inventory and projects original Settings lifecycle with exact retained observations, protected host/default, safe inactive editing and original reconnect ownership; future-action selection remains separate. Attached Serve now projects original listener inspection, exact model-scoped loopback start and exact-reference stop with portable requests, full listener identities, fixed grants and original operation/Service ownership. Attached acquisition now projects explicit native preview/pull with independent grants, immutable selection, consent, original host cache policy and retained operation ownership; minimal clients preserve exact metadata without local transfer features. Attached Downloads now observes and controls the original single transfer through exact Service/download references and independent fixed authority, preserving native pause acknowledgement, publication and reconnect ownership. Native TUI/Web now share serialized attach-or-embed and exact loaded-owner/listener controls. Attached TUI now supports bounded host Models/Devices observations, configured/cached load and original cache maintenance. Discover browses fixed-host sources and pinned repository metadata and edits sources against the exact original document. Transfers pages original checkpoints; Downloads observes and controls the original live transfer even without local acquisition support. Explicit TUI preview and confirmed pull use the original Service and an immutable selection. TUI Profiles pages the host namespace and edits named profiles through retained Settings operations without activation. The Rust SDK connects without embedding and runs exact model registrations through owned handles, including a backend-free client against the CPU host. Collected foreground handles use the original Service collector and preserve terminal results across explicit cancellation. A backend-free reader inspects the host’s original region, preparation, checkpoint and authoring metadata through the SDK and MCP; producer features and grants still govern access. Attached TUI/Web can use a named profile’s reviewed chat mode and token limit for one exact-owner run, without host activation. Backend/device overrides and artifact streams stay open. Public OAuth/remote TLS retain separate consumers; broader invalidations require their original owners' actual publication coverage. Ready ROCm, CUDA and resource/capability lanes proceed independently. Later transport/profile/dynamic-memory/GPU recovery work remains with its actual consumer — [phases](programmable-service/IMPLEMENTATION_PHASES.md) · [API](programmable-service/API_AND_PROTOCOLS.md) · [checklist](programmable-service/TODO.md).
- [ ] P1 serving-and-speculation — @pvl — l5 CUDA `.8B`/`2B`, x2 ROCm `.8B`/`2B`/`27B`: source-real correctness/paged/prefix/fused 2/4/8-row cohorts accepted; multi-token prefill + autoregressive refill/regroup now fast under matched opt1. Public CUDA serving passes4K/8K/16K on both small models,0.8B32K has one full pass, and paged2B32K passes32766 tokens in224.80s. Same32K-capacity1024-token A/B is283.22s contiguous-streamed vs28.56s paged-resident (~9.9x). Generic cold-start smart config now jointly resolves Qwen `state_policy` + `cohort_width` from fresh runtime admission: Exclusive=ignore user knobs, Enabled(default)=user values override Auto per knob, Disabled=no Auto; score=resident weights > wider 8/4-row cohort > Contiguous tie. Default2B32K/1024 Auto-selects paged and passes in26.51s exact. Existing `active=8` SDK with cohort width unspecified Auto-selects8 for both Contiguous/user-Paged halves and publishes `{8}` at135.979/133.004 tok/s exact. Nix-realized vLLM0.33.0/cu130 correctness now passes exact local0.8B/2B on L5 without Podman; the frozen wheel graph is store-realized and an optimized CUDA-graph smoke passes, so the retained concurrency=1/4/8/16/32/64 paired matrix is next on L5 before the exact-commit X2 ROCm campaign. Independent populated all-state-domain closure remains open; X2 ROCm remains environment-gated — [details](serving-and-speculation/TODO.md)
- [~] P1 numerics-and-context — @pvl — exact prefill 47 + decode 48–50, lifecycle/capacity and final gate pass; active-context/2B reference inputs missing — [details](numerics-and-context/TODO.md)
- [~] P1 memory-and-streaming — @pvl — 32K storage/execution policy is materially closed:0.8B32K has one full public-SDK pass;2B32K passes the full32766-token retained cell with Paged64/64, and canonical default startup Auto-selects paged when contiguous would stream. Final CUDA admission independently clamps provider capacity to original-actor live free VRAM while preserving configured headroom. CUDA-forward source-page transfer now retains the verified `TensorWindow` itself through the existing checkpoint and uses the original actor's bounded owned-window H2D directly, removing the superseded pinned/Bytes copy chain. Matched 2B/32K prompt48 streamed feedback is38.46s vs39.36s at `b839920`; cache-promotion41.00s, moved-pinned44.88s and direct-SSD/cache-bypass41.77s variants were rejected. A same-tree one-page CUDA retirement-ring Qwen A/B is rejected at39.281s vs38.323s serial (~2.5% slower); production remains serial at that boundary and default smart config avoids it when paged state enables resident weights. The model-neutral primitive remains dormant/reusable across backends: CUDA `OwnedCudaEvent` and HIP `OwnedHipTransferRetirement` implement `RetirementMark`, with zero-cost CUDA/HIP ring aliases over the shared `TransferRetirementRing`. Shared completed-root reuse, allocation-free common-frontier reconciliation, exact partial-tail paged COW ownership and canonical physical allocation+range identity are active; CUDA-forward prepared sets, streamed-head transfer binding and production HIP resident-text workspace/root binding use canonical ledger identity. Remaining work is additional real identity consumers plus cache-aware direct/async IO and broader authenticated streaming tiers — [details](memory-and-streaming/TODO.md)
- [~] P1 cpu-gpu-optimization — @pvl — forward kernel/transport checks pass; exact whole-model parity before measured tuning and the matched benchmark campaign — [details](cpu-gpu-optimization/TODO.md)
- [~] P1 pipeline-composition — @pvl — recursive primitives/pipelines/profiles; shared execution adapters active, reuse current adapters in Fabric; Qwen expansion deferred — [details](pipeline-composition/TODO.md)
- [~] P1 cli-device-routing — @pvl — unified run/config/source/device selection; preserve behavior through Fabric SDK/CLI migration — [details](cli-device-routing/TODO.md)
- [~] P2 model-execution — @pvl — current Qwen CUDA forward owns source-real fused 2/4/8-row contiguous+paged transport, complete-domain prefix reuse, event-backed/multi-flight primitives, retained stateless + multi-token attention/GDN prefill, reduced 4/8-row GDN layout selection and bounded paired-page KV gather with fused inactive-tail fill. Latest matched opt1 short-wave is135.236 tok/s contiguous/132.949 paged (~1.7% wall-time gap); current68-token refill is169.837/160.919 tok/s. Rejected A/B mechanics are retained dormant rather than deleted: lane regroup, copy+tail-zero,17 BF16 GEMM strategies (including restored terms64 shared-row, paired-boundary and K64 weight-cache variants), recurrent tiled transpose and GDN occupancy variants, with zero production consumers. The restoration sweep also repairs default/qualification/CUDA-native test cfg drift; the largest native-qualification lane is external-SIGKILL incomplete. Public graph serving deliberately remains Native. Large same-contract CUDA numerical acceptance still depends on approved references; populated small HIP and resident27B work remain separate. X2 is shared: preserve other owners and verify only ZeroGravity's incremental resource delta retires — [details](model-execution/TODO.md)
- [~] P2 model-acquisition — @pvl — [details](model-acquisition/TODO.md)

- [~] platform-and-release — @pvl — user-priority product/platform parity, CUDA provider separation and musl support; Gemma 4 last — [details](platform-and-release/TODO.md)

## Icebox

- [ ] multimodal — [details](multimodal/TODO.md)
- [ ] distributed-execution — [details](distributed-execution/TODO.md)
~~~~~

### Owning Uncommitted sections

#### cli-device-routing

[.agents/plans/cli-device-routing/TODO.md](../plans/cli-device-routing/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

### UX-11 — user-priority native presentation and diagnostics (28 Nov)

Design: [TUI polish follow-up](../cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md).
- [x] A: explicit search focus, bare numeric views, retained filters,
  compact brand/profile rail, narrow Nav; mouse/actions and tiny
  terminal preserved.
- [x] B: exact-source task observations in selected Models pane,
  original verification bytes/files, shared download counters,
  requested/resolved backend, runtime registration/device, last
  observed native result; distinguish missing weight role.
  Safe Web action wire carries stage/counters, not native error text.
- [x] C: typed action failure propagation and local/public boundaries;
  timestamped mode-aware operational sink, real verification progress,
  bounded private retention, foreground stderr/journal, explicit
  file/format/level. Actual L5 source/runtime/capacity reproduction,
  configured CUDA original 0.8B real generation and retirement passed.
  Focused process, Rust, strict feature-specific Clippy and Web gates
  passed; assembled process regression wired and passed.
  Full assembled gate passed at UX-11D closeout. See CURRENT_HANDOFF.
- [x] D source-aware guidance: shared manifest layout and canonical
  route classification; TUI/Web compatible choices and structural
  action refusals; actual planner differentiates missing payload,
  unsupported format/consumer and unavailable runtime. Auto checks
  CUDA compiler/binding and exact HIP PCI before selection; native
  numerical policy requires HIP. No post-selection fallback or
  metadata-derived admission.
  Actual L5 Web inventory, missing/unsupported source refusals,
  unavailable plain GPU bindings, configured HIP exact resource
  refusal and configured Auto->CUDA original 0.8B generation passed;
  native PTY/Web, focused integration and strict lint passed.
- [x] D native Nix launch contract: x86-64 Linux default uses Cargo
  defaults, portable CPU packages separate; shared pinned GPU SDK
  paths/header view/library closure, matching cudarc SDK version,
  normal wrapped launch. Actual derivation evaluation passed.
- [x] D native package realization/physical qualification on L5:
  28573dc0/3ec574ab shared packaging fixes; normal trusted Nix
  realization, unchanged locks, complete source integrity and native
  release. Actual clean wrapper startup, physical discovery, Gemma
  source refusals, HIP exact 503 capacity refusal, Auto CUDA Qwen0.8B
  11+3 tokens and joined retirement pass. No manual SDK environment.
  Portable/cross CPU feature boundaries preserved. See CURRENT_HANDOFF.
- [x] Assembled private-network gate complete across exact unchanged-source
  resumes: 2620/0/112 (327 Rust suites, no duplicate interrupted results).
  Acquisition/serving, portable release, PTY/Web, installer and scripts
  passed. UX-11D accepted; see CURRENT_HANDOFF.

### Other deferred work

- [x] L5 execution picker follow-up: one Automatic entry for an
  unconstrained default profile; keep distinct inherited policy only
  for a constrained profile. Backend-wide automatic placement and
  compatible exact backend/PCI pairs, no Auto per-device duplicates.
  CPU shown with GGUF-required reason on original Qwen; other unavailable
  backend-wide choices explain structural/compile refusals. Disabled
  selections cannot apply. TUI and Web use the same route projection;
  load-time physical admission remains unchanged. Actual signed package
  projected all seven choices for the original 0.8B, with disabled CPU/
  Vulkan and no Auto duplicates. Real native PTY displayed them, refused
  disabled CPU selection, applied CUDA and retired. Final combined
  CPU/acquisition/TUI/Web strict Clippy and 68/0/2 tests passed;
  minimal Web and TUI/cache strict Clippy and Web build/5 tests passed.
- [ ] Assembled gate follow-up after 48c00b22: current run passed fmt,
  architecture, HIP/Vulkan/CUDA compile and default CLI compilation.
  Canceled during default strict Clippy after 545s of cold rebuilds to
  finish relevant focused checks. Full unchanged-source prior
  fda84c16 gate 2629/0/112 remains historical evidence, not a fresh
  gate pass. Resume remaining original gate, without reopening physical
  launch/PTY evidence unnecessarily. Logs target/l5-execution-picker-
  assembled.log and l5-execution-picker-final-focused.log.
- [ ] Ordinary original-source CPU execution remains a separate model/
  backend capability; do not label original Safetensors as GGUF or
  present an unsupported CPU fallback.

- [x] Provider-first Models discovery initial implementation: Local /
  Discover / Transfers, HF/GitHub/local source selection, named source
  editing, curated references, explicit search, repository/variant/file
  browsing, direct repository URL and local locator commands, existing
  acquisition preview/confirm and original Downloads/control authority.
  Live provider metadata and immutable closure preview passed; original
  Web HTTP and browser smoke, native PTY navigation/mouse and offline
  configuration tests passed. Full isolated gate: 2629 passed, 0 failed,
  112 ignored across 327 Rust suites; portable release, PTY/Web, installer
  and scripts passed. Source removal is not model eviction.
  See [CLI documentation](../../../docs/CLI.md) and
  [Models design](../cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md#models).
- [ ] Additional source adapters and polished native source CRUD forms;
  native currently uses the existing typed configuration editor for
  source changes. Web browses preconfigured local roots but does not
  grant new filesystem access. Keep existing local model execution
  admission and capability boundaries. See model-acquisition TODO.

- [ ] Optional deeper exact per-request/phase and individual layer
  observations; keep profiling explicit and capability-bound.
- [ ] Optional terminal background helper only with dependency/offline
  approval; conservative Auto fallback must remain truthful. No additional
  theme catalog or persistent layout store now.

- [ ] Broader catalog presets, conversation history, dedicated graph
  visualization and unsupported routes remain explicit future scope.
  Existing direct text/JSON structural inspection is accepted.
- [ ] Extend advanced direct provider forced interactive/JSONL presentation
  and aggregate component download control without changing independently
  published receipts; existing direct provider progress and legacy sequential
  component executor remain valid. No general concurrent download scheduler,
  persistent event history or automatic partial deletion introduced.

### Reviewed source checkpoint — 24 Oct

Historical source20 .8B first-use refusal (two attempts after readiness) remains
recorded. Current21 repairs it within the finite accepted scope above.
- [~] Shared pre-Client transactional admission: accepted `f4746c23` adopts
  the original envelope before HIP source Client/runtime bootstrap; actual
  Qwen refusal/retry passes without leaked reservation or fencing.
  9ae6dd1e/e06213a5 now share exact context-free CUDA PCI and original
  configured provider reservation before Client on ordinary/pinned Linux
  CUDA routes, actual identity adoption and original live downward clamp
  with unused cold credit released. Real Qwen HF peer refusal (no new
  observed compute owner)/retry, pinned live fit and retirement, HF C1,
  GGUF pipeline/selective unload and HIP V2 C1/C8 pass. Existing Vulkan
  diagnostic attachment compiles. Logical pre-admission is conservative;
  current free memory still observed on actor after bootstrap when
  necessary. cbd2c119/197c2e26 add original shared host-backing constraint,
  immutable scoped caps, latest visible cgroup-v2 hard constraint, shared
  cold fit and real HIP local VRAM/driver intersection (no host/GTT sum).
  Original host lifetime upper remains logical; check actual next cold
  allocations. a6548863 extends original preadmission to ordinary Linux HIP
  and guarded native HIP; guarded exact-adapter Vulkan intersects local VRAM
  total/current use before original registration. Equal declared physical
  roles return no inter-domain transfer; distinct domains explicitly refuse.
  3b5a520d/fc38db03/e1decff5 close bounded explicit named Linux Vulkan
  registry reuse and physical admission: actual peer refusal/raced/warm
  reuse, independent envelope retirement and portable healthy/unknown.
  14bbbd48/5d952364/5a7535e7 qualify actual coherent mapped Vulkan
  producer on the original range and charge. No implicit zero-copy from
  colocated placement. Non-Linux, general host-visible GPU backing
  aliasing and OS hard-memory guarantees remain open.
  Minimum shared foundation exit review in the full plan; shared CLI
  presentation (UX-1) now accepted above, preserving the original runtime/selector.

### Review and authorization

- [ ] Recheck live source, ownership and accepted model/backend evidence before
  implementation; preserve root README, other plans and active implementation.

### Explicit source-form addition — 24 Oct

- [ ] Accept local paths, catalog/model names, `hf:`, `gh:`, `http:` and `https:`
  through one shared source selector and the existing acquisition/cache identity
  contracts. Recognized source schemes take precedence over local YAML suffix
  classification; only a local `.yaml`/`.yml` selector implies a run document.
- [ ] Resolve already acquired immutable exact sources, reject ambiguous variants
  and preserve explicit acquisition guidance when absent. URI parsing/resolution
  is not inference qualification. Reuse provider parsing/source identity rather
  than a second downloader or format-specific run loop; dry-run stays read-only.
- [ ] Every new CLI semantic option has a typed v2 field. Unit1 implementation
  and tests precede ROOT guarded fresh-mtime merge; final assembled gate remains
  required. Future split/NPU/remote units retain separate qualification.

### Proposed unit 1 — useful local run policy

Deliver one local command that selects a qualified whole-model CPU/GPU route,
explains exclusions and safely refuses without silent backend/source changes.
This unit does not claim automatic layer splitting.

- [ ] Normalize `run`, backend aliases and common task flags into one library
  request; preserve compatible existing invocations and actionable diagnostics.
- [ ] Extend the canonical pipeline document/compiler to proposed v2 with one
  model table, explicit model/pipeline entrypoint and typed run policy/task/
  diagnostics; do not introduce a separate config interpreter or runtime.
- [ ] Implement unambiguous positional model/config and explicit selectors;
  selector-free run loads only absolute-XDG/HOME `abird/zerogravity/config.yaml`.
  Missing/unreadable/invalid config fails without fallback or initialization.
- [ ] Implement CLI > selected config > built-in resolution with per-field
  provenance, origin-correct paths, whole-list replacement and explicit boolean/
  zero/empty semantics. Preserve alias equivalence and final constraint checks.
- [ ] Migrate model metadata to `--model-config`; cover every existing task,
  tokenizer, teacher-ID, prefill and audit option with typed config equivalents.
- [ ] Retain bounded strict YAML/graph validation; check the complete merged
  document before effects. Declared routes remain inert under run; graph and
  recursive execution still need their independently qualified implementation.
- [ ] Resolve exact local source and bounded task/model requirements through
  existing adapters; catalog/metadata status grants no executable capability.
- [ ] Add read-only inventory and stable physical identity resolution; derive
  actual vendor/backend support and deduplicate cross-backend aliases.
- [ ] Implement strict ordered allowlists, CPU-terminal semantics, local-only
  auto and all-neural-stage forced-backend checks before preparation.
- [ ] Implement current-memory observation with explicit provenance/age/unknown
  status, OS/cgroup constraints and host/UMA domain relationships. Do not reuse
  `max_memory` as free memory or mutate established operator ceilings.
- [ ] Resolve a safe default operator-ceiling/bootstrap policy once for a new
  process before context effects, so bare `run` needs no manual resource caps;
  preserve established domains and benchmark/serving controls.
- [ ] Integrate complete cold/prefill/decode/native/compiler/state/output costs
  with original ledger snapshots and authentic existing backing/reuse. Close or
  expose pre-admission context-bootstrap gaps; unknown costs cannot claim fit.
- [ ] Implement configurable headroom, all-GPU full-fit scan and qualified CPU
  fallback; explain missing split support when a model would otherwise spill.
- [ ] Revalidate and admit through original owners; bound safe startup replanning,
  preserve unknown-work fences and retain all submitted owners.
- [ ] Provide `devices list`, `--dry-run`, `--explain` and structured refusals
  without hidden execution/network/cache mutation during diagnostics.
- [ ] Validate the assembled unit on approved source/hardware/backend tuples;
  document actual supported tuples and unavailable current-resource probes.

### Proposed unit 2 — local layer spill with real state

Deliver one source-qualified model that cannot fit on a single allowed GPU but
runs through admitted legal local groups and, when allowed, CPU remainder.
Coordinate with existing memory/distributed/composition owners, not a second
implementation of their allocator or task engine.

- [ ] Define source-specific indivisible groups and embedding/head/shared-weight/
  MTP ownership; produce one complete feasible placement before any preparation.
- [ ] Extend original arbiter with all-or-none multi-domain admission if needed;
  collapse aliases and UMA domains, preserve prepaid-envelope/sublease rules.
- [ ] Integrate original state shards, typed activations and actual event/reader
  transfers into the existing prepared physical plan and fair workers; join all
  Ready events before the original SessionAuthority publishes one logical root.
- [ ] Prove same-backend multi-GPU and GPU↔CPU compositions separately before
  enabling each; qualify mixed CUDA/ROCm/Vulkan only with its own evidence.
- [ ] Verify full-logit/complete-state following-token parity, cancellation,
  partial preparation, transfer failure, unknown work and complete retirement.
- [ ] Compare full CPU and each feasible single/split route with complete cold/
  warm request costs; show capacity enabling separately from speedup.

### Proposed unit 3 — qualified roles and explicit peers

Future separately authorized work, not prerequisites for local command delivery.

- [ ] Introduce semantic stage-role constraints without model-family CLI routing
  branches; preserve full-run forced-backend policy and common allowlist.
- [ ] Qualify actual trained draft/MTP source and recursive state semantics;
  distinguish native MTP depth from supported proposal length.
- [ ] Add an NPU provider only through existing region/state/lifetime boundaries;
  prove end-to-end benefit versus available GPU draft and no-speculation routes,
  including transfer/verification/rejection/shared-domain costs.
- [ ] Resolve explicitly enrolled peer aliases to authenticated identities and
  capability/topology epochs; standalone auto performs no remote discovery.
- [ ] Coordinate bounded all-or-none holds through original per-host ledgers;
  implement authenticated transfers and exact state shard publication/fencing.
- [ ] Qualify first two-host contiguous layer/local-state composition on approved
  sources/hosts; report directional network/copy/crypto/queue costs and loss.
- [ ] Keep remote inference APIs that hide region/state contracts outside native
  device routing; no SSH/shell or implicit artifact downloads for placement.
~~~~~

#### cpu-gpu-optimization

[.agents/plans/cpu-gpu-optimization/TODO.md](../plans/cpu-gpu-optimization/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

### P3A — fresh ordinary ROCm readiness review (27 Nov)

- [x] Synchronize exact accepted Phase2 L5 commit to clean X2 via
  verified incremental bundle (02b4fbb2). Restore missing locked Linux
  crate inputs from L5 into private execution Cargo home, no network.
- [x] Ordinary HIP cold automatic/explicit cohort selection through
  shared existing profile; explicit device envelope within live
  headroom. Typed CLI/config and original SDK semantics; no extra
  engine. Strict comparison input/output/total usage completeness.
  Signed 50f6e276; focused and full isolated assembled gate passed
  (2,603/0/112, 326 suites, 519s). Exact implementation synchronized
  to X2 and offline release build passed.
- [x] Recover exact approved vLLM0.33.0+rocm72 closure, user-authorized
  acquisition with unchanged pins; verified signed Nix cache restore,
  final locked offline build and GC root. Actual gfx1151 BF16 GEMM,
  optimized public original 0.8B/2B/27B C1/C8, 81/81 exact IDs/usage
  and joined retirement. No model download or TLS/signature bypass.
  Handoff/baseline record scope and logs.
- [x] Actual public native 47+3 C1/C8 (0.8B/2B), 27B C1; exact
  24/24/75GiB envelopes, original IDs and full usage, joined
  retirement. Width8 actual publications at both small C8 cells;
  width0 explicit control. Rates 23.26/41.28, 10.59/29.47, 2.22
  tok/s respectively, sequential 0.8B C8 23.89. Scope/logs in handoff.
- [x] Fresh paired optimized 0.8B C1/C8 baseline after pinned restore:
  24.1796/65.21545 and 42.62495/226.56605 native/vLLM tok/s;
  exact response IDs/text/usage/finish, accepted owned retirement.
- [x] Fresh paired 2B C1/C8 at pre-region f79dce28: native/vLLM
  10.53485/40.1755 and 30.67695/144.6099, exact response IDs/text/
  usage/finish and accepted owned retirement.
- [x] Fresh paired 27B C8 at 54b2c910, same 75GiB configured
  envelope, 5.8652/13.51425 native/vLLM tok/s, 32 exact timed
  requests and four joined provider retirements.
- [ ] Fresh paired 27B C1. No historical ratio as acceptance.
- [ ] Complete assembled gate remainder. P3C gate 1785/0/97 across
  237 completed suites, 1200s timeout during serving-only rebuild;
  strict production lint and physical region qualification passed.
  Resume remaining checks; no repeated physical A/B required.
- [x] HIP native V2 compact device greedy feedback (f79dce28):
  shared BF16 reduction and committed packet, resident embedding gather;
  cold prepared arena, original root/flight, reference profile preserved.
  Actual original 0.8B differential and 0.8B/2B/27B C1/C8 public
  canaries passed, with real sampler stages and retirement.
- [x] Native V2 direct/residual RMS source-exact row region and flattened
  GDN post-normalization gate (54b2c910). Shared guarded arithmetic,
  retained staged reference, existing scratch/physical flight. Exact
  physical operator differential and 0.8B/2B C1/C8 47+3/16 native A/B
  pass, 216 measured requests, 4 retired processes. Short C8 +20%/+15%,
  long C8 +9.75%/+6.12%. Do not infer vLLM parity.
- [ ] Measure and close remaining native costs, including temporal/GDN
  and attention regions, ragged/stateful
  cohort work, paged/prefix reuse and sustained refill. Reuse existing
  shared primitives and original state owners; do not promote by
  compile-only or narrow timing. No separate GPU engine.


### Expanded owner target — 30 Oct

- [ ] After correctness: optimize CUDA `.8B`/`2B` on l5 and ROCm `.8B`/`2B`/`27B`
  on x2 across fitted active contexts and C1/C4/C8/C16/C32/C64. High concurrency
  belongs on sufficiently capable hardware; preserve actual active/queued widths.
- [ ] Beat the matched, pinned vLLM baseline in every required feasible run;
  diagnose losses, retain all samples and separate throughput/latency metrics.
  Prefer simple shared-layer fixes and measured hot-path changes. Finite source
  diagnostics and old timings are not current ordinary-serving performance.
- [ ] x2 compute/memory/storage use is authorized without routine requests;
  do not relax numerical/source/ownership contracts to obtain a timing win.

### Current source and campaign boundary — 27 Oct

- [x] Call-free Qwen source plans (`ad82feb`/`f7ff4f9`), complete parameterized
  GDN runtime schedule (`fe228ab`/`52bfb51`) and serial comparison tooling
  (`1921db1`/`1d278ed`) are integrated. These are planning/source/host changes,
  not a current whole-model or performance qualification.
- [x] Production source-free queue/worker qualification passes C16/C32/C64
  offered populations with actual active<=8 scheduling, health, cap refusal and
  cleanup. Native Qwen remains at most B4; client width is not kernel width.
- [x] Resume and close the `29b491d` primitive review. The accepted inert series
  is integrated as `ea66b3a`/`68393e5`/`6b4a2ec`/`441fa64`; source/ABI/status,
  alias and SM86 compile/reflection checks pass, with no backend/launch permit.
- [x] Source-derived non-GDN projection/attention lowering is integrated under
  the existing physical owner; the 28-Oct ordinary checkpoint supersedes the
  older open implementation item. Production routing remains qualification-only.
- [ ] Run current-source `.8B`/`2B` model, cached, fault, shutdown and fitted-context
  qualification plus final full gate. `.8B` native/reference inputs were recovered
  offline on 29 Oct and fresh phase-1 capture passes with the existing 8 GiB
  reference host profile. Ordinary cuBLAS initialization now refuses a private
  driver export-table call before model math; preserve allocator ownership.
- [ ] Run the one serial campaign specified in
  `../serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md`. Preserve the
  historical `2B` C16 loss and all cap/resource asymmetries; no new benchmark
  was executed in this checkpoint.

### Current correctness-first order — 26 Oct

- [~] [Shared vLLM/llama.cpp correctness policy](../numerics-and-context/CORRECTNESS_POLICY.md)
  across all models; .8B initial/cached47–50, then genuine long contexts and
  CPU/CUDA/ROCm/Vulkan. All agents GPT-6.1 Sol xhigh. Earlier B4/C16/27B order
  below is historical; no new performance or27B capture before correctness.
- [ ] Preserve case5 FAIL101 and quarantine. Original default vLLM N1/B4 also
  has the same six QKVZ BF16 differences at frontier47 with identical inputs,
  input RMS and48 prior planes. Width-specific original agreement and model
  accuracy are distinct; no arithmetic substitution or failed-run relabel.

### Current B4 takeover — 25–26 Oct

- [ ] Current B4 → fresh optimized matched C16 (.8B +2B) → x2 original27B,
  latest owner order; no C2. Base `d0fff261`, all246 signatures verified;
  README unchanged. All current lanes: GPT-6.1 Sol xhigh, owner override.
  Owned run.
  Final evidence index.

#### a857d45 — validated fixture repairs

- Current l5 route legitimately reads all23 original model members and approved
  CUDA/source-reference inputs; no grant change/download. Original relay denial
  remains historical. A3 source1772 digest
  `3e336ffdc40efa93a46bd6d86584b016365b8d087e8ce39d72a7b4e667856fea`.
  Canonical opt3/thinLTO/codegen1 build CLOSED0; fmt,3transport+7typed pass.
  CLI `871e9fed…7117`, N1 `1679b955…8c3b`, B4 `00c6d4d7…7875`;
  exact CompilerArtifact/frozen alias lineage retained. Full isolated
  `scripts/check.sh` CLOSED0 (1890 passing Rust executions,89 ignored; source/
  installer/script gates pass), original TERM/KILL/single-reap/group/EOF closure,
  source/README stable. Serving-SDK qualification remains separate.
- Reviewed fixture fixes release completed access/readback/output aliases;
  retain every historical case plus finite/sticky/isolated-status/guard controls.
  Current grouped oracle physically PASS58grouped/232per-row, all12 independent
  mode closures resident0/events0/arbiter0/unfenced. CPU4344 + finite301 PASS.
- HOST fixtures use already declared8GiB and independently priced permanent
  tokenizer baseline, exact ledger/class/reservation closure; GPU quotas and
  mathematical predicates unchanged. A2 baseline B4 and N1 both FAIL101 under
  HOST4; actual B4 HOST5481465815B >4294967296B. Preserve both failures;
  historical queue cost is a distinct domain. A2 source1771 is separate.
- All original26 executed on A3:24 physical/CPU passes, case6 diagnostic2B
  export0 (unqualified), case5 continuous N1/B4 comparison FAIL101. All26
  process owners closed with actual EOF/TERM/KILL/single-reap/group absence.
  Case5 first projection differs; reported producer9 bytes differ and error
  retirement retains2469431001B/pending1/rootsets9/unusable. In-process close
  FAILED; process closure does not erase it. Exact original23 projection passes;
  this is explicitly NOT all26 green or complete continuous qualification.
- Separate actual .8B15-transition/35-event export CLOSED0, healthy source/model
  retirement resident0/events0/rootsets0. Both-family full original30 comparisons
  now CLOSED0: each15transitions/35events/4344current+8112original sections,
  576unrounded sums/fullstate/fullV/natural feedback exact, no ID normalization.
  This is width/schedule-specific composition, not an independent original
  public trajectory. Case5 error is deliberately fenced before Ready; no unsafe
  retirement patch. Exact26 remains false.

#### SDK replay and serving — unchanged a857d45 runtime

- Initial SDK qualification seam: physical proofs used overlay NVRTC7c67c6b5…,
  while unchanged original serving recipe pins Nix12.9.86 NVRTC4b8c4db1…;
  builtins also differ. Runtime compiles through NVRTC; matching version labels,
  counters or final tokens do not prove full-tuple equivalence. Serving-SDK
  physical/math replay preparation underway, with exact frozen A3 binary aliases
  and original owners; no substitution/retag. First Nix grouped test native0
  passes all12modes/58grouped232per-row; SDK identity observer REFUSES
  Btrfs maps-device0:36 versus stat-device0:38 (inode matches). Outer1,
  adapter0/test0, complete original owner closure. Preserve source55edcd92
  and this rejected attempt. Reviewed V2 retains held DSO/directory FDs,
  read-only Btrfs mount/filesystem identity, kernel VMA link/inode and stable
  namespaces/root. Root28 metadata controls and isolated CPU probe pass; no
  permission changes or blind device-check waiver. Fresh V2 case10 also native0/
  adapter0/outer1: all required actual DSOs witnessed, healthy process closure
  and postchecks, but two `/proc` observation errors (ENOENT/EINVAL) remain
  latched. V2 sources473156b3 and rejected receipts are immutable. Focused CPU
  lifecycle investigation must establish the observation stages before another
  adapter/replay; no missing identity or interrupted snapshot is accepted.
  CPU probes subsequently reproduced terminal and live VMA races; V3 stages
  snapshots transactionally and requires original WNOWAIT proof for terminal
  exceptions. Its41 controls/10 CPU lifecycles pass, but actual case10 again
  native0/adapter0/outer1:54 complete snapshots precede a libcuda VMA error and
  four child-root errors classified live. Source/post/FD closure passes; SDK
  remains unqualified. Preserve V3 `dc912480`, driver `f1f00a50` and actual
  root observation `426cfb77`. Review bounded live identity measurement and
  exact loader retention before another adapter; do not guess teardown cause.
  V4 explicitly bounds identity to one simultaneous live snapshot, with all SDK
  supply FDs held and checked through original cleanup. Source review and51
  controls pass; actual case10 still native0/adapter0/outer1: two earlier VMA-link
  ENOENT errors prevent establishment despite52 successful snapshots. Preserve
  sources `f289996d`, driver `4ba87ed6`, root observation `87638c6a`; SDK remains
  false. Investigate acquisition-time topology changes with independent source
  review and CPU evidence before another physical attempt. No retrospective
  classification or qualification of the rejected V4 run.
  V5 `f79a08a2` validates a separately witnessed acquisition discard, with no
  mappings/count credit, then requires a fresh stable simultaneous3 checkpoint.
  Held SDK/DIRFD SHA/identity checks and original process ownership continue
  through cleanup. ROOT+independent review,61 controls and actual integrated CPU
  lifecycle pass; all four older SDK attempts remain false. Fresh Nix-SDK exact26
  now executed:24 physical/CPU passes, case6 diagnostic export0, case5 native101
  with numerical and in-process retirement failure. All26 SDK/source/process
  closures pass; exact original23 projection passes. Separate .8B export0 and
  both full original30 comparisons pass on this tuple:15transitions/35events,
  4344current+8112original sections/576unrounded sums/allstate/fullV/own roots,
  no identifier normalization. Original26 and complete continuous certification
  remain false. Fresh both-model matched API/HTTP checks precede any C16 release;
  no current timing result or speedup claim.
  First API08 refuses the old23-key health schema against current Rust26 fields;
  actual outer1, original container/process/group/log closure healthy, no warmup.
  API2B stopped before provider launch (outer-15); both remain unqualified.
  External HTTPv6 strict current-schema adapter preserves raw observations,
  HOST model+backend+serving conservation, DEVICE, compiler/readiness and source
  initialization predicates. ROOT38HTTP+18C16 source controls pass; independent
  review clean. Separate source review confirms direct case1 genuine .8B
  initial4, both-family five-frontier N1 and original30 cached composition cover
  the declared finite request recipes; no original26/fullcontinuous grant.
  Fresh v6 .8B API CLOSED0:24requests/192tokens per provider exact, cold/whole/
  workload compiler0, both original owners/source/postproof closures healthy.
  API2B also CLOSED0 with the same24requests/192tokens per provider, compiler0
  and complete original owner/source/postproof closure. Fresh HTTP08 CLOSED0:
  actual N1→mixed cached4/refill, all5requests/36tokens fresh-stock exact,
  cold/whole/workload compiler0 and original owner/source/postproof closure.
  HTTP2B also CLOSED0 with the same five-request/36-token chronology, fresh
  stock equality, compiler0 and complete owner/source/postproof closure.
  ROOT released the exact reviewed finite-profile C16 commands for both models.
  Both fresh quiet SAME-ATTEMPT stock→ZG C16 populations now CLOSED; original
  rate AND wall predicates unchanged. Original26/complete continuous remain false.
  First controller refuses coordinator's overlapping output layout before any
  provider/timing; original record retained. Corrected disjoint sibling outputs
  pass the original guard for both models; source/profiles/qualification unchanged.
  A3 cudarc bindings select `cuda-13040`; fallback-latest is enabled, but the
  original selection cause is not independently captured. This is a separate
  identity from observed NVRTC12.9 and driver595.91.07. No ABI change
  or general compatibility grant follows from passing physical scopes.
  Full source gate passes. Fresh v6 serving API/HTTP pass for both models;
  original runtime P16 and matched provider P4 remain distinct.

#### Closed C16 measurements and remaining work — 26 Oct

- Actual corrected C16 ROOT64250 CLOSED1/full stdout+stderr EOF retrieved;
  .8B controller0,2B controller1. All four original provider owners/container/
  process-group/single-reap/full-log closures healthy; full original30 source
  proofs revalidated after each provider group. Each arm completed16 offers/
  128tokens,0errors, client peak16/native peak8, all native compiler intervals0.
  A3 opt3/thinLTO/codegen1 source1772 and frozen CLI871e9fed…7117 unchanged.
  No C2/C32/C64, extra samplers, predicate waiver or asynchronous completion.
- .8B stock98.2827tok/s,1.30237s; ZG111.1738tok/s,1.15135s. Original rate AND
  wall pass. Four genuine INITIAL4 publications +28cached B4 publications,
  16 independent initial roots/128committed rows/864physical model token steps.
- 2B stock96.8627tok/s,1.32146s; ZG84.1017tok/s,1.52197s. Original rate refusal
  retained; pair-index/final remain INCOMPLETE/false despite both measured arms
  and healthy cleanup.16 genuine N1 initializations +28cached B4 publications,
  128committed rows/864physical steps. No2B performance pass or both-model win.
  Single measured wave/model, no confidence-certified performance claim.
  Both closed review;
  actual-results SHA58ec6b242aac7cb4c3f07c41b29af32ffdb78b91b98e98680aa5c58dc769df79.
- Strict x2 SSH now actually verifies existing alias/address ED25519
  `SHA256:acPQLnW/MfwchrrYkM/TB9eVeTWrnaA5efNPrEJZ2U0`, via prescribed
  100.100.1.1/tailscale0 route; known_hosts bytes unchanged. NativeUID1000,
  machine8280a2085c2247e4bb49a5ac1bcd1582/boot40a8634b-bd7c-4cb0-b127-d0fde2a4f37d.
  Current kernel7.2.10/AMD MAX+395; CPU-visible33263382528B total,
  15343521792B available <16GiB gate; sysfs VRAM103079215104B is separate.
  Disk1769526714368B available. All31 exact Q27 members+source parent and exact
  image store/runroot absent. Existing host Nix Python3.13 metadata/RX verified,
  SHA85ee2b9c…a4a5, not executed; prescribed/PATH python3 absent. No device open,
  inference, downloads, store/recovery/privilege changes or memory repartition.
  Current resource review.
- [l5 benchmark container termination](BENCHMARK_CONTAINER_TERMINATION.md):
  original55 artifact pins revalidated;16original Rust files+Cargo manifest
  authenticated. Fresh corrected17-row journal query adds actual stop-actor
  scope start; container death follows by5.288610s on wall/boot-monotonic clocks.
  The pinned application ran as PID1 without a serving shutdown handler;
  owned cleanup used `stop --time 5`. Cleanup-timeout escalation is the supported
  leading inference. Later foreground PGID cleanup cannot explain the earlier
  container death. Fatal signal/sender and OOM remain unproven; hold stays.
  Native status137, stock0, both16/16 measured requests and healthy independent
  owner closures remain distinct facts. Exact-actor follow-up has2rows, no
  fatal-signal evidence; the earlier empty kernel query proves no OOM absence.
  That forensic review invoked no Podman, model/device execution or SSH.
  Preventive shutdown/evidence fixes now land as50abaf7/c84b987: real model-free
  process/PID1 controls and actual cached-image Podman stop pass0/no escalation,
  ledger0/exactCIDabsent; full gate0. This fixes new-source shutdown, not the
  historical missing signal/OOM trace. Original-model/backend qualification and
  capture holds remain separate; no benchmark or inference grant.
- Q27 frozen original9 revalidated; current owner-readback caller54641525 differs
  from frozen ae75a695. Unchanged validator calls source_open(plan,pins), while
  repaired caller requires state: independent validation ABI blocker. Preserve
  both authorities; next repair must be explicit owner-layer source, retaining
  all math/inputs/helper/resource/gates, with focused lifecycle/validator checks.
  Additional isolated natural-window source fixture CLOSED0:11tests pass,
  all source pins stable. It does not exercise this caller/validator ABI or
  establish capture/inference. Full runtime source gate remains the A3 result.
- Next: diagnose original26 case5 numerical/error-retirement failure without
  relaxing comparisons; review2B dispatch cost with phase evidence before any
  optimization; retain the container-termination hold pending actual signal/OOM
  evidence; replay required model/backend shutdown against the new source before
  future benchmarks, then establish the
  already-authorized exact x2 image+31 model files, verify a genuine CPU/RAM/
  GPU-owner window and all G1–G6 gates, then supervise original natural27B
  capture+independent validation. Capture remains unstarted; no short substitute.

### Current source checkpoint — 24 Oct

- [~] User extends both-model sequence to C16, thenC32 andC64; NO C2. Implement
  genuine populations and honest active8/B4 observations. Latest user direction:
  resume all parallel tracks now. The78 signed logical commits are complete;
  C16 correction, Qwen27B, Gemma4, Vulkan, HIP and shared queue have independent
  Pi lanes. ROOT coordinates builds/physical ownership and quiet timings.
  Default pending count unlimited, optional configured cap, actual HOST
  admission unchanged. C32/C64 follow queue acceptance. C16 correction and
  grouped controls run separately from product source; old drafts preserved.
  Audit/store latest and best verified matching historical C1/C4/C8 plus new
  bands, with source/profile and stock arm from SAMEattempt, no cherry-picking.
- Historical source20 first-use refusal remains failed:446→448 attempts after
  readiness. Source21 fixes the two observed state recipes and passes actual
  both-model API/HTTP/C1/C4/C8 with cold/whole compiler0; see Committed above.
  Preserve original failed20/source15 artifacts; no warmed substitution.
- [~] C16 both executed on frozen21. Clean2B: ZG78.7859tok/s,1.62466s;
  vLLM95.9974tok/s,1.33337s. Each16offers/16completed/128tokens/0errors,
  original semantic/source/owner closure healthy, actual active8/B4 and compiler0.
  Rate refusal is a measured performance loss, not numerical/cleanup failure.
  First.8B timing overlaps audit scan; one repeat105.7331vs96.6544tok/s has an
  extra sampler and remains diagnostic, not quiet/best evidence. No third rerun.
  Scope review.
Historical source13 checkpoint (superseded by source20 above): ROOT adopted models118 plus source-bound2B
cachedB4 as one guarded173path unit (172effective/46new), fresh mtimes and
README/lock preserved. Full1629/selected492 source equality verified MAIN/ISO/
donor; optimized joint CLI/N1/B4 release13 CLOSED0, both-family actual nonlaunch
admission CLOSED0. Current23 CLOSED1: original19 and genuine2B trajectory/export/
healthyretirement pass; first new2B cached-conv fault fails an unchanged compound
retention assertion without its actual snapshot, last2 faults unrun. Source-first
fixture diagnosis continues; original SAMEPRIOR comparison of the healthy
closed trajectory now passes all15transitions/30plain+observed calls,8112sections/
576unrounded sums/fullstate/fullV/natural bits. Source13 only; serving/benchmarks
stay held until fault qualification. Combined strict,20sharedCPU,
5ABI-source controls, format and authentic2B inventory/reopen pass; excluded
vendor-test Cargo refusals stay explicit. Source-derived provider upper
4,767,472,640B within4608MiB and HOST4,080,276,698B within4GiB; fullhead remains
resident and only cachedB4 is admitted for2B. Its actual successful trajectory
fits this finite admission and retires healthy; whole fault/math/serving/speed
qualification remains open. Diagnostic14 only prints actual fault snapshots,
retains all assertions and changes no production source. Source11/12 below
remains the last accepted measured checkpoint.

Earlier numerical checkpoint24Oct: fixture-only source8/412paths exported all15
genuine transitions/35events/1,648,529,280B, with healthy source/native retirement
and final host/device0. Original same-prior reference3 now PASS: all15transitions/
30plain+observed calls, fullstate/fullV/24sums/natural bits and all controls exact.
Loaded320roles unchanged; final source/engine/process/container/group/EOF closure
healthy. Explicit state-initialized compositional proof, not a separately generated
original public trajectory. Earlier adapter failures and cross-width N1 diagnostic
remain preserved. Fresh API8 PASS24offers192tokens/provider, wave16actualB4
flights/64rows; ragged N1. Separate event-driven HTTPv2 now PASS: all5 genuine
N1prefills, A→mixed cachedB4, completedA→replacementE/refilledB4,5publications/
20rows/36natural tokens exact against actual same-cap original stock outputs.
All original source/owners close; v1's metadata-only adapter failure preserved.
Finite A4+BCD/E8 correctness scope, not a timing or general cancellation grant.
Quiet C1/C4
CLOSED0: ZG66.7151/17.5611 versus vLLM37.3407/49.0326tok/s. All32offers256tokens,
four original owner/source closures exact; singlepass preliminary. C4 regresses,
C8 hard-held. Separate direct diagnostic4 CLOSED0:185compiler trips/1480spans,
all8offers64tokens/source/owner/clock closure exact. In its3.72236s wave,79first-use
trips consume3.10167–3.10218s parent union; NVRTC2.18533–2.18585s and module load
.84863–.84915s are nested. Later decode/second wave have0compiler spans. This is
instrumented attribution, not a fraction/updated result of the quiet benchmark.
Shared admitted exact-recipe readiness now passes14distinct CPU contracts and
intended all-target strict configurations; independent Sol review finds no
must-fix. ROOT merged52guarded paths with fresh mtimes into MAIN/ISO source9
(420selected/1583complete build files); rootREADME unchanged. Optimized joint
CLI/N1/B4 release9 CLOSED0. Its actual18-case physical batch CLOSED1:16 cases
refused before inference at the compiler ABI guard; two N1 matrices first passed
their301 standalone finite checks, then correctly refused installing a fresh
compiler policy on that already-used actor. All18 original owner/group/one-reap/
fullEOF closures healthy. Installed CubeCL deliberately sets
`CompiledKernel.io=None` for handwritten kernels (conservative access analysis),
while the private PinnedKernel factory already enforces physical ABI<=32. The
new policy conflated optional access metadata with the actual ABI. Reviewed
four-path successor10 now merged MAIN/ISO; nine contracts and intended full
integration strict pass. ROOT verified all1583build files MAIN/frozenWORK plus
420selected MAIN/ISO and unchanged rootREADME; optimized joint build88097 CLOSED0.
The unchanged301-case qualifier now has its own original-owned fresh process;
reviewed19-case adapter requires its success/closure before all18model scopes.
Preserve release9/failures. Actual19physics97239 CLOSED1: standalone301, both
whole numerical matrices and all4B4 scopes PASS;12N1faults stop at stale fixture
accounting after expected retained/fenced/no-publication outcomes. All19 original
owner/group/one-reap/fullEOF closures healthy. N1 deliberately admits4608MiB
provider even for.8B; actual512MiB backend adds to5GiB, rather than the old
provider-only expectation. Reviewed fixture-only successor11 derives exact sum
from actual healthy leases, checks bothDEVICEowners/classes plus originalHOST
source/backend owners before/after. One guarded file applied MAIN/ISO/WORK;
optimized affected N1build93562 CLOSED0, unchanged CLI10/B4/libraries reused
byte-exactly. Fresh19batch25323 CLOSED0: all19 source/state/fault/lifetime scopes
and original owners pass; all12 exact HOST/DEVICE fault ledgers emitted. API94011
CLOSED0:24offers192tokens/provider exact, original sources/owners close. Genuine
HTTP70470 CLOSED0:5N1prefills→mixedB4/refill,5offers36natural tokens exact;
same-cap actual stock reuse explicit, compiler attempts/keysource/PTX deltas0.
Quiet current11 C1/C4 unit24047 CLOSED0: ZG67.7996/101.984 versus
vLLM37.4208/49.023tok/s; C8 gate passed, unit39371 CLOSED0:100.46vs61.9783.
All48offers384tokens/source/sixoriginalowners exact, compilerattempt/keysource/
PTX delta0; actualC4/C8 each16B4flights64rows,C8peak8. Single-pass preliminary,
pinned0.31 eager/BF16 recipe, no full parity/confidence grant. Fullgate17 stops
only at owned fixture formatting; rustfmt-only source12 applied MAIN/ISO/WORK,
CLI11/production unchanged. Fullgate18session56242 CLOSED0:1756Rust/0failed/
89explicitignored/271suites/allscriptchecks; full1583MAIN/WORK and420selectedISO/
README unchanged after gate. Current.8B checkpoint accepted within its finite
source/profile/singlepass scope. No budget or
production change from fixture correction/formatting. Isolated2B source-bound
cachedB4 family specialization now active; N1prefill/partialfallback retained,
authentic2B RMS/projection/catalog/reference and exact fit required.
Original2B B4 discovery passes all8calls/all24boundaries/all42state domains.
Capture1's exact fullimage layout refusal64/48absent FApackets stays failed.
Reviewed capture-only catalog pins54discovery+twoactual late-reflected fullimages;
fresh capture2 CLOSED0, all selected arguments present/driverfail0/all8scopes/
fullV/natural4×8 plain-observed exact. ROOT verifies source320/632/fullpayload,
all64original package members and both original process/container/group/reap/
fullEOF closures. No image hash normalization. Expected-only original reference
and complete native metadata do not grant ZG math/fit/serving or N1→B4
continuation; the shared2B implementation and independent SAMEPRIOR proof remain
open. Original failed capture is unchanged.
No new physical/performance grant. Actual detached
backend384MiB HOST/512MiB DEVICE uses the original domains; model quotas remain
unchanged. Exact pooled RMS definitions replace duplicated source metadata;
anchored bounds fit, fresh live inventory remains required. Live same-actor
compiler counters and actual retained lease charges are exposed for qualification.
CLI6 measurements above are historical; current CLI10/11 results and fullgate18
are the accepted checkpoint. Run the next complete gate last on the assembled
2B/model contribution; gate16 covers preceding316 only.

### Ordered adoption — 21 Oct

Owner-authorized optimization is active for physically qualified short-HF
profiles; wider profiles require their own source/state/natural-serving parity.
Qwen27B/Gemma integration continues independently in parallel checkouts. Keep
large end-to-end units and distinct claims; run the full gate last on the
assembled batch rather than after each helper.

Stronger22Oct batching clarification re-read/acknowledged: related implementations
and parallel source contributions assemble before coordinated physical/HTTP
validation; collect related failures and rerun affected coverage. Next complete
check.sh follows the assembled portable-arithmetic/Gemma-contract/CUDA work,
after meaningful physical checks settle. Internal diagnostics and focused
compile guards resolve concrete blockers; no separate per-helper acceptance
cycle. Reuse unchanged oracle/source/lifecycle evidence.

Current owner order (23 Oct, supersedes older target/timing order below):

Owner's latest merge sequence:

1. Finish shared pools, transfer retirement rings and related C8 optimizations;
   qualify the assembled source and run fresh matched .8B C1/C4/C8 timings.
2. Resolve full2B head residency within the declared profile and integrate the
   Astra shared engine/model operations/family/model architecture changes.
3. Merge genuine BF16/HF continuous request batching; implementation proceeds
   independently now, preserving independent roots and partial-batch fallback.
4. Rerun matched benchmarks after batching: .8B first, include2B if ready.
5. Finish2B correctness/performance and add C16. C16 requires a real16-request
   workload and explicit server/admission profile; the old8-offer/active8
   protocol cannot establish C16 support by changing only client concurrency.
6. Merge Vulkan/HIP, Qwen27B and Gemma4 contained units as each becomes ready;
   continue isolated implementation now, without waiting for benchmark closure.

Three Sol HIGH implementation slots: prepared recipe/late binding; Qwen27B+
Gemma/HIP native ownership; genuine BF16 batching. Astra HIGH is architecture,
planning and redesign only. ROOT coordinates source merges and serial physical/
timing ownership.
Extra independent lanes stay queued when the three slots are occupied.

Owner resumes all tiers in parallel: shared physical13 is now guarded/integrated
MAIN/ISO345, with original Gemma/math/modes/README preserved. One physical owner,
summed explicit model quotas, detached authentic source/native retention and
namespace accounting; logical564/0/58ignored/provider+default strict PASS. Astra
architecture-only review accepts/no must-fix. Required local release2 and both
models' full original CUDA/source/state/all5fault/API scopes PASS, including
explicit streamed2B head faults. x2 native3/portable6/rawtransport12 PASS;
corrected shared4 HIP/Vulkan healthy/unknown PASS. Initial fixture Oracle
shadowing failures and interrupted original controller remain preserved; fresh
case13 replay restores coverage without inventing lost local closure. ROOT
reviewed/merged only fixture lifetime correction as345v3; production unchanged.
B4 body/policy/worker and Qwen27B native consumer continue in parallel; next
Astra residency/set-key pass is architecture only. Final assembled gate pending;
measured release stays316. Physical scope.

Current MAIN/ISO410 assembles continuous34 and compiler-lifetime7. Dynamic KV
uses two direction-only keys with existing readonly controls; genuine canonical47
N1 roots can enter mixed cached47..53 cohorts/refill. Grouped transport/key/bounds,
CUDA/default strict and compiler library562/lifetime7/CUDA-BLAS strict PASS;
Astra focused review finds no must-fix. Complete compiler units remain attested.
ROOT optimized joint release5 PASS. Coordinated actual finite B4/state/lifecycle/
zero-retirement and3unknown cuts PASS; both .8B/2B N1 full matrices/faults PASS.
The source5 mixed N1→B4 RMS equal-frontier refusal is corrected in source6 by
one shared input-geometry validator, preserving each source/root/permit. Grouped
strict checks and all2401 cached-frontier shape combinations pass. Optimized
release6 and affected finite B4/lifecycle/zero-retirement/3unknown cuts pass.
Actual mixed[47,48,49,50] now reaches arithmetic, then fails byte comparison of
same-prior N1 versus B4 at SSA value9 (layer0 post-attention residual; earliest
divergence then unresolved). All5 original process/group/one-reap/fullEOF
closures are verified; failed callback retains original fence. Sol traces the
lowest responsible operation; no tolerance/oracle substitution or continuous/
API/performance grant. Fresh API/quiet comparisons follow corrected fullstate
qualification. Independent models113 passes5strict cuts/907CPU/2comparators on
400v4; contextual410+113 affected strict/166boundary/7compiler-owner checks also
pass with all jobs closed. RMS3/source6 remains excluded from that donor proof.

Fixture-only source7 diagnostic now isolates the earliest observed N1/B4
difference at QKVZ projection2, before Conv/GDN: all4 embedding/InputRMS operands
and48 consumed physical prior planes/row exact; QKVZ differs6/7/4/1BF16 words.
Original owner/group/EOF closes completely. This does not establish original
B4 correctness. Sol prepares a bounded expected-only export plus original-runner
state-initialized same-prior continuation, sequentially after ZG closes. Exact
full24/24sums/42prior+candidate/fullV/natural checks remain required. No captured
values enter production or grant independent public-original trajectory parity.

Latest measured finite B4 source is400v4. Cold initialization
now performs a real admitted zero upload and preserves original initialized
Write/completion guards; complete source bound host4,285,247,927B and
provider2,935,637,504B stay under unchanged4GiB caps. Required release2/3 PASS;
release3 changes only the fixture's truthful two-reducer+four-packet-copy count,
CLI/N1 binaries byte-identical. Actual B188 prefill plus7cached calls PASS all24
boundaries/all42 priors+candidates/24unrounded dual sums/fullV/32natural outputs,
and capacity/precancel/latecancel/stale/all-none/lineage checks. All3 submitted
cached unknown scopes PASS original quarantine/fence/owner closure. Full matched
API PASS24offers192tokens perprovider including ragged/full source and process
closure; wave8 performs16actualB4 flights/64fused rows, ragged remains N1.
The six-path correction retires B4 records on the same original armed source
flight before the shared prepared set. Fresh release4 actual matrix/lifecycle,
healthy zero-retirement and all3 submitted unknown cuts PASS; host/device final0
on healthy close. Fresh API24offers192tokens/provider PASS with16realB4 flights/
64fused rows in wave8. Original failed retirement results remain preserved.
Quiet singlepass C1 ZG67.2592 vsstock37.1156tok/s; **C4 regresses to11.7555 vs
49.4752**. All32offers256tokens exact and four original owner/source closures
healthy. C8 remains held until C4 superiority; no profile promotion/full parity.
First four C4 requests take~5.128s versus second four~0.315s; source proves lazy
compilation, including60 position-specialized KV recipes. This is not a measured
compiler wall fraction. The Basic diagnostic matrix passes but stores no events:
with compilation caching off, records remain unpersisted observations. No cache
policy change or compile fraction is inferred. Dynamic controls reduce KV to two
recipe keys; isolated meaningful checks are underway with continuous33.
Genuine canonical47 N1→mixedcached47..53/refill/cancel source is frozen33paths;
CPU/strict/worker checks PASS, physical qualification pending. Wider prompts stay
N1 pending authentic native qualification. Final assembled gate LAST; gate16
still accepts preceding316 only.
B4 unit.

- [ ] Shared compiler lifetime/readiness: fix checked all-exit raw NVRTC cleanup,
  retain/fence uncertain destruction and partial module loads; establish actual
  context-lifetime host/device ownership before eager exact-recipe preparation.
  No global DryRun, dummy roots or unpriced cache. Existing model-local128MiB
  loader is host scratch, not a persistent CUDA context charge. Numeric ceilings/
  complete fit remain unresolved; Sol HIGH implements the contained foundation.
  Astra architecture.
- [ ] After current C8/refill and source113 qualification: shared prepared matrix/
  compact IO reuse, temporal work, optimized eligible GEMM/attention/GDN, pages/
  full-domain prefix/COW, admitted prefetch and graph replay. Preserve numerical
  profiles; source113 CPU-order dot is not TensorCore/BLAS parity. Family and new
  model gaps are queued in model-execution; no hardware eligibility by name.

Gemma44 diagnostic source now integrated MAIN/ISO343 after binder316 gate16.
Frozen MAIN314+44 actual x2 HIP matrix PASS7cases/55completed/52commits/all35/
fullV/all15KV, zero mismatches; fresh unknown0roots/full16GiB fence and original
source/process closures PASS. One1MiB synchronous source page remains a
correctness baseline. New source-neutral physical owner and simultaneous
prepared sets need their own actual checks; no Gemma serving/performance grant.
Current HIP actor still refuses a second live native set; bounded lifecycle
extension remains in the next shared native-consumer unit.
The Astra follow-up
selects nonzero, never-reused logical streams through every actor cache/IO/driver
lookup, immutable source-service Client views, explicit cold32GiBprovider/
64GiBdevice/32GiBhost with two12GiB quotas and conservative compiler retention.
These are provisional design ceilings; complete cost/actual fit is unproved.
The Astra residency/set-key follow-up
accepts a private key carrying logical set plus the FULL original KernelId,
bounded full-Eq actual-driver routing and immutable SingleCompat/Scoped modes.
Sol HIGH implements separately from single-source Qwen numerics. Gemma's next
parallel unit retains repeated projection weights, widens exact row launches,
skips optional diagnostics before readback construction and uses original private
feedback/publication. Exact source selection/complete cold peaks precede fixed
profile admission; old16GiB proof remains distinct. Tied head768MiB plus2MiB
scratch is design arithmetic only; PLE full table4480MiB is not needed to stop
repeated projection uploads. No measured speedup or new fit claim.

Latest accepted shared-head extraction:290selected source paths, real exact
issuer/member/expert-range binding; both models' complete physical/state/fault/
API checks PASS. Full isolated gate13 PASS1737Rust/0failed/88ignored/269suites/
allscriptchecks. Shared implementation owns operand/residency/native invocation;
family adapter owns roles/tie/SSA/publication. Timings below remain the earlier
storage/rings release2. Native14+core2 and opt-in Qwen full4 convolution-state
transport now accepted301selected paths:198core/86Qwen/549GPU/8nativeartifact
tests and strict complete-feature checks PASS. Required release both models'
complete physical/state/fault/API scopes plus forced-streamed2B faults PASS.
Full isolated gate14 LAST PASS1747Rust/0failed/88ignored/269suites/allscriptchecks;
source/rootREADME unchanged. Actual x2 native3 +affected HIP/Vulkan transport12
also PASS, scoped to four native kernels and BF16 transport. No Gemma/Qwen27B
inference or fresh performance grant.

Successor shared CPU arithmetic now reviewed/integrated302selected paths:
explicit original normal-domain exp profile closes authentic H48 cached producer
and all786432state words bitexact, preserving legacy negative control. Actual
full64 replay3 now passes two independent sessions, each one INITIAL token ID11
then one cached token ID353,
all1040records/240896000float words/fullV/all112domains/ALL4Conv frames bitexact;
source/owned closures and finalhost0 pass. Four qualification-example corrections
are integrated MAIN/ISO. Natural/long/GPU/native/serving/performance remain open.
Existing native301 qualification/timings stay scoped to their immutable sources.

Prepared recipe successor now reviewed/integrated314selected source paths.
Sol HIGH implements; Astra HIGH architecture-only review accepts/no must-fix.
Same record/ForwardPlan: shared topology/source semantics, genuine per-request
operation/provenance and original physical/state authority. Exact source cache40
retains4MiB/shape, conservatively160MiB; request record bound512KiB replaces4MiB.
Warm binding runs outside cacheMutex. Core201/Qwen87/GPU549/default+provider
strict PASS; original joint release and both models' complete real source/state/
fault/API scopes plus forced-streamed2B faults PASS. Fresh .8B C1/C4/C8:
ZG64.8742/63.5759/60.7789 vsstock37.9990/49.3562/62.3861tok/s
(+70.73%/+28.81%/−2.58%). All48offers384tokens exact/all6owner/source/group/
container/EOF closures healthy. Singlepass/no confidence claim; C8 superiority
still unmet. Source/site/native checks and wrapper allocations remain; no
zero-allocation claim. Full assembled gate15 LAST PASS1752Rust/0failed/89ignored/
269suites/allscriptchecks after the four qualifier example corrections;
314selected sourcepaths/rootREADME unchanged. Frozen release/timing retain
their original pre-qualifier snapshot, with unchanged CLI/library bytes.

Shared binder unit Sol8 now reviewed/integrated MAIN/ISO316:
existing ColdModel owns bounded40 immutable analyses; warm actual-call/operator/
producer checks run outside cacheMutex before scope/attempt. Original source/
member/SSA/role/head checks stay in cold analysis, downstream physical/state/
native authority remains late. Retained first-record witness +site metadata
guarded inside512KiB/entry, full20MiB+64KiB host inventory. GPU551/0failed/
54ignored/provider+default strict PASS. Original joint release and both models'
complete real source/state/fault/API scopes plus forced-streamed2B faults PASS.
Fresh .8B C1/C4/C8 ZG67.2018/63.8830/60.9713 vsstock37.6230/50.4311/61.6415
tok/s (+78.62%/+26.67%/−1.09%). All48offers384tokens exact; six original
source/owner/group/container/full-EOF closures healthy. Singlepass only; C8
superiority remains unmet. Final assembled isolated gate16 PASS1752Rust/0failed/
89ignored/269suites/allscriptchecks;316sourcepaths/rootREADME unchanged. Source
and performance claims remain scoped to this frozen release. B4 loaded/inventory
changes reconcile against this donor. Genuine batching precedes further N1
microtuning.

Previous timed frozen storage/rings release2:287 MAIN/ISO selected source paths;
strict6,193core+543GPU tests and standalone default/CUDA/HIP/Vulkan/all-provider
targets pass. Both actual301finite+40natural/fullV/all42state/all5fault matrices
and matchedAPI24offers192tokens perprovider pass. Explicit forced-streamed2B
mid-head unknown/cancel also verifies original transfer retention/quarantine.
Fresh .8B C1/C4/C8 ZG62.3484/60.7822/57.4249 vsstock38.0862/49.9539/61.8017
tok/s (+63.70%/+21.68%/−7.08%).2B C1 ZG43.3738 vsstock37.6126tok/s
(+15.32%): full1017118720B resident head, explicit native4608MiB vsstock
request4096MiB+KV512MiB/no harddevicecap. Host4096/device5120MiB unchanged.
All timing owners/source/group/EOF closures closed. Singlepass/no confidence
claim. Native remains N1; C8 superiority is unmet. Full isolated gate12 PASS
1734Rust/0failed/88ignored/266suites/allscriptchecks;287sourcepaths/rootREADME
unchanged. Genuine B4/B8 batching remains open.

Previous checkpoint: frozenpair9 shared prepared content keys, cold GDN/FA copy
definitions and immutable source-seal reuse assembled with portable21/Gemma13/
diagnostic6,260MAIN/ISO sourcepaths exact. Strict focused checks/joint release
and original301edge+40natural/all5fault/matchedAPI checks PASS. Device counts/
fault scalars unchanged; cold cohort metadata +1400B is priced. Quiet C1ZG61.5227/
stock38.5419(+59.63%),C4ZG62.4174/stock49.6312(+25.76%),C8ZG62.5204/
stock61.2769(+2.03%)tok/s. All48offers384tokens exact/all6 originalowner/source/
EOFclosures reconciled. Singlepass only; small C8 margin is not stable confidence.
Full isolated gate11 PASS1724Rust/0failed/88ignored/266suites/allscriptchecks,
260sourcepaths/rootREADME unchanged.2B actual301edges+40natural/all5faults and
matchedAPI24offers192tokens eachprovider PASS. Quiet2BC1 ZG0.5298/stock37.0680
tok/s (stock69.97x);16offers128tokens exact/both originalclosures reconciled.
Further2B bands held for shared storage/streaming repair. Source shows1.017GB/
970uploads+streamwaits perforward; full attribution/fit remains open. Parallel
pool/boundary audits and shared APIs linked above.

Previous source checkpoint: shared ordered-enqueue actor6 passes frozen pair8
original301edge+40natural/all5fault/API checks; actual dispatch/finite/fault
scalars equal pair7. Full isolated gate10 PASS1715Rust/0failed/88ignored/
266suites/allscriptchecks over220selectedchangedpaths, source/rootREADME
unchanged. Quiet pair8 C1ZG60.8262/stock38.2050(+59.21%), C4ZG60.9697/
stock50.6970(+20.26%), C8ZG60.4256/stock63.2563(−4.47%)tok/s. All48offers/
384tokens exact; ROOT checked all6 originalowner/source closures. Preliminary
singlepass, no confidence claim or2B promotion. Current actor CPU/GPU-envelope
diagnostic precedes next optimization; earlier pair7 remains historical.
Portable corrected transport12 actual HIP/Vulkan modes separately pass on x2;
arithmetic10 actual HIP/Vulkan modes pass exact finite CPU-profile boundaries
and original fault/ownership closure; reviewed21paths merged MAIN, combined
gate pending. Gemma13 source contracts also merged; whole-model GPU remains
unqualified. Actor8 diagnostic closed with64exactforwards/432steps/all owners,
whole device-clock envelope.615946s/nestedHead.099558s, hostforward.860439s.
258usercycle samples/0lost identify allocator scans, kernel-key hashing and
driver submission; no wall/GPU percentage attribution. Prepared immutable key
unit proceeds without math/cap changes; no2B timing.

- [ ] **Parallel implementation, third merge — genuine BF16/HF request batching
  (owner directive,23Oct).** Develop the physical multi-request unit now; merge
  after current storage/residency/architecture fixes, before further N1 microtuning.
  Start with genuine canonical47 B4/B8 initial prefill (188/376 total tokens)
  through SAME independent roots into decode and correct partial-batch fallback;
  extend mixed frontiers through shared engine
  cohort/binding/workspace APIs. Reuse existing root-cohort publication, but
  implement compatible BF16 attention/GDN/projection lowering rather than
  enabling the older GGUF/F32 path. Preserve independent row states, natural
  feedback, fair work, cancellation/quarantine and current resource caps.
  Validate row permutations/full logits/all states and physical/API behavior,
  then matched C1/C4/C8; preserve the C1 fast path. Request batching is distinct
  from operation fusion; no speedup or superiority claim before measurement.
- [ ] Lift reusable source identity, bounded immutable reads, prepared bindings,
  actual-flight indices and resident matrix transport into shared components.
  Select qualified implementations using complete host/device live costs;
  a family adapter may restrict mathematics without duplicating common policy.
- [ ] Shared resident-backing pool + immutable layout/access metadata + bounded
  transfer/frame retirement, from23Oct parallel source audits. Keep existing
  model traversal/publication and current root/lease freshness; price live,
  idle and unknown owners until actual retirement. Expose minimal common APIs
  through existing prepare/bind/submission/completion objects. CUDA/HIP pinned
  staging and Vulkan queue/mapping need their own physical proof; no inferred
  speedup or zero-copy claim. Follow the coherent units in the linked design.
- [ ] Demonstrate superior matched .8B C1 AND C4, then run C8. Only after all
  three wins, optimize/benchmark2B. Keep original quality/source/caps and report
  single-pass uncertainty. Latest prepared-binding release1 observes C1+78.62%/
  C4+26.67%/C8−1.09%; C8 superiority remains open.2B head residency is fixed;
  actual physical/API pass and C1+15.32% with the explicit4608MiB profile.
  Genuine batching precedes wider fresh timing bands; stable superiority is unproved.
- [ ] Merge Qwen27B/Gemma contained units as ready in parallel. Their later GPU
  qualification/benchmarks use pvl-x2's AMD gfx1151 through ROCm/HIP.
- [ ] Bring Vulkan implementations to CUDA parity independently; AMD uses HIP,
  not an implicit Vulkan/CPU substitute. Preserve one engine/physical service,
  independent roots, fair work and completion/quarantine through each provider.
  Read-only pvl-x2 inventory confirms96GiB GPU memory, existing ROCm7.2.4 and
  RADV/Vulkan. Availability/compilation is not numerical or performance parity.
  [Shared components and backend implementation units](BACKEND_PARITY.md).

- [ ] **OPT-01 matched short baseline:** after parity, established same-source
  C1/C2/C4/C8 profiles, original ABBA+BAAB/offered-load controls, real TTFT/true
  token ITL/E2E tails, correct committed/delivered SLO-goodput and failures.
  Separate unprofiled timing from CPU/driver/kernel/copy/IO diagnostics; pin
  actual binary/profile/caps/EOS rather than retagging old GGUF workloads.
  Quick .8B canonical wave8 C1/C4 baseline completed: ZG0.9557/0.9511 output
  tok/s vsstock38.5021/49.6408. Owner23Oct now requires fixing the gap and
  beating vLLM first;2B/full repeated/ragged timing deferred. C8 pair6 is now
  completed above; earlier C8 cancellation is superseded. Preliminary
  single-pass result, no repeated-run confidence or stable-tail claim.
- [ ] **OPT-02 reusable bindings:** profile then qualify stable leased row/
  workspace metadata, bounded diff uploads, compact device feedback and removal
  of redundant source/state/readout copies in the original actor. Source/root/
  epoch/physical generations and unknown-completion ownership stay authoritative.
  After the current short baseline, measure the1MiB streamed vocabulary head's
  actual source reads/copies/launches. Qualify admitted larger windows or full
  residency where the complete model/root/workspace inventory fits; retain
  streaming when it does not. Investigate sharing serial cold-geometry storage
  by genuine liveness/alias proofs rather than summing six separate cohorts.
  Both are performance hypotheses, not measured gains or permission to raise caps.
  Current source uses485/970 authenticated1MiB reads+H2D+kernel+same-stream
  checkpoints per .8B/2B Head. Existing .8B original full-table selected-head
  actor offers a reuse path. Raw508,559,360B .8B table addition stays below the
  present4GiB provider/host upper bounds, before deriving new exact overheads;
  original estimate is now superseded by actual .8B validation below. 2B cannot
  inherit that fit claim; evaluate larger tiles and proved workspace reuse.
  Active isolated resident-head unit reuses original full-table actor, keeps
  same arithmetic/source/private ownership and actual4GiB/5GiB caps. Separate
  warmed-process CPU profile now closed healthy: sampled user CPU cycles57.573%
  SHA256,15.202% BF16 finite scanning,10.195% actor spin,7.341% memcmp. Private
  stripped addresses classified from actual instructions. These are CPU cycle
  fractions, not wall/GPU percentages; perf-stat file was empty. Static30.31GiB/
  31,040sync per64forwards is not a measured time percentage.
  Assembled resident .8B passes actual40 natural calls/all5 prompt lengths with
  exact boundaries/fullV/all-state/feedback and pressure/stale/precancel/retirement.
  Actual resident head508,559,360B; source-derived provider upper2,625,406,976B/
  host upper3,397,702,556B fit unchanged4GiB limits. Conv/recurrent/lastFA fault
  cases pass; head-unknown exposed verifier's old streamed-only error recognizer.
  Exactly2 resident strings added behind unchanged error/index254/fault20|21/
  actual-enqueue gates; two affected Head faults await rebuilt fixture. Vendor117
  CPU guards pass. No speedup or complete new-batch acceptance claim yet.
  Follow-up physical Headunknown+cancel PASS; matrix40+all5faults complete.
  Quiet resident CLI2 diagnostic8requests/64forwards exact, owned source/retirement
  closed: forward6.907854s, bind_program3.629112s, enqueue3.021396s,
  complete/readback0.148894s. Nested Head0.005158s,0H2D/0checkpoints/1native per
  call; prepare includes forward, so totals must not be added. Instrumented
  wave7.115s is not an unprofiled performance win. Next substantial host unit
  addresses reusable cold construction and attempt-local state proofs while
  preserving dynamic root/session/generation/fence/cancel/ownership checks.
- [ ] **OPT-03 prepared optimized regions:** close existing production graph
  admission in the serving plan; qualify exact producer/consumer fusion,
  prologue/epilogue layouts, finite decode/prefill/verify shape variants and
  source-derived packs. Preserve materialized casts/reductions, aliases and
  effective fused read lifetimes. Fewer graph submissions are not fewer kernels.
- [ ] **OPT-04 temporal/fair work:** extend existing native sequence batches
  with actual multi-token dense/GDN prefill and fair mixed-work chunks; retain
  independent state and profile-specific arithmetic. Serving owns scheduling
  integration; memory owns pages/prefix/COW. Re-run short concurrent baselines
  after singles and meaningful combinations before larger contexts.
- [ ] **OPT-05 state/residency composition:** full-domain compatible prefix
  intersection, pages/COW, exact source chunk/pack sharing, safe scratch reuse
  and bounded transfer readiness through existing owners. Benchmark cache hits,
  cold arrivals, long prefill versus decode, memory displacement and fair tails.
- [ ] **OPT-06 larger dense source:** after long-context prerequisites, original
  27B execution using authenticated layer/row windows, coalescing/batch reuse
  and admitted prefetch. Price every required dense matrix plus activation IO;
  a sparse expert cache cannot turn this checkpoint into a sparse model.
- [ ] **OPT-07 optional proposals:** target verifier/all-prefix rollback first,
  then bounded n-gram/Recall/suffix and compatible trained MTP/block drafters.
  Joint finite cost policy considers batch/graph/depth/IO/retained state and
  selects K=0 when it loses. Exact distribution, seeded trace, numeric profile
  and quality changes are distinct gates. No acquisition/training implied.
- [ ] **OPT-08 nested profiles:** reconcile primitives→recursive pipelines→
  profiles with the pipeline-composition plan. Compile/in-line/specialize closed
  regions through the original engine; no per-token interpreter/search, new
  serialized IR, model loop, allocator or publisher. Structural design can
  proceed in parallel; new framework implementation must not delay parity.
- [ ] **OPT-09 deferred capabilities:** typed sparse selection, grouped experts/
  protected SLRU/hotsets/replicas, deterministic PLE/Engram IO, source-dependent
  shared-KV/liveness, hardware-specific MMA/PDL and derived weight/state codecs.
  Activate only for qualified Qwen/Gemma variants, then other model/device work.
- [ ] **OPT-10 promotion:** source/full-logit/all-state/natural-output, actual
  cancel/pressure/unknown-completion/fair serving and complete isolated check.sh;
  repeated complete-request benefit including cold/setup/memory/energy and
  negative cases. Do not multiply external gains or promise universal superiority.

### Owner follow-up — 21 Oct, reuse/harness/target coverage

Contract: [profiles, components and reuse](../pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md).
Implementation remains behind the ordered parity/baseline prerequisites above.

- [ ] Qualify [cross-stage residency/fusion](../pipeline-composition/REGIONS_AND_PROFILES.md#resident-values-and-cross-stage-lowering--owner21-oct)
  through the original engine after baseline: compare ordinary, resident-chain,
  graph and fused paths; retain intermediates/feedback on device where eligible,
  report actual H2D/D2H/device traffic, host waits and reasons for required
  bridges. Preserve arithmetic/declared approximation, original commits,
  lifetimes/cancel/fairness and measure complete-task benefit/negative cases.
- [ ] Complete the dedicated [ExLlamaV3 investigation](../fabric-vnext/PRIOR_ART_AND_REVALIDATION.md):
  pinned kernel/packing/transform/codec consumers, shape/model/backend limits,
  KV, batching/graphs, CPU offload and partition seams; exact file/dependency
  licenses and static C/Rust ABI versus direct-port disposition. Add independent
  fixtures and map mechanisms into existing plans; existing EXL3/QTIP calibration
  design is not missing and must not be duplicated. Initial scoping is not a
  completed audit or a new entry in the completed416-mechanism inventory.
- [ ] Implement native kernel-contract comparison/fixture support, reusing or
  directly porting suitable TensorFold harness/leaf code after license/ABI
  review. Add planted rounding/reduction/NaN/tail/no-write/alias/source defects
  and prove every expected rejection. Invalid hardware configurations refuse
  before launch. Keep broken controls test-only; independent oracles, actual
  model/all-state/physical checks and full isolated check.sh remain required.
- [ ] Implement the useful kernels/components identified by these investigations
  through existing providers, using static-native reuse first and faithful
  direct ports when unsuitable for linking. Qualify the implementation as well
  as the harness; an upstream passing test is not local runtime acceptance.
- [ ] Specialize first for the NVIDIA cards on both existing machines, then
  prioritize Strix Halo/gfx1151 ahead of all other new hardware and cluster
  work. Keep broad model/device/platform compatibility as the long-term target,
  with portable paths and actual per-target gates; retain the separate gfx90c
  hold. Hardware order does not alter parity→short→long→dense27B model order.

- [ ] Bench and hyper-optimize in strict user order:
  Qwen3.5 2B, dense Qwen3.8 27B including SSD/coalesced layer-window streaming;
  Gemma4 E2B/26B/31B; Qwen3.8 Flash-Next Q2/~3.5-bpw/Q4
  and MTP/drafter/n-gram pipeline. Optimize complete
  request goodput with the same model semantics, source quant
  calibration and StateRoot precision. Do not change the
  Renoir/gfx90c launch hold or assume measured superiority.
  Routed-expert streaming applies only to later source-defined MoE variants.

- [ ] Keep the local Renoir/gfx90c hold: 2B initialization aborted and automatic resets wedged it; no further launch/reset/recovery or Drop-retirement proof is implied.
- [ ] Establish controlled cold/warm request baselines across all five GPU/three CPU optimization targets; accepted five backend profiles do not mean five cards or fleet-wide maximal capability use.
- [ ] Qualify capability-selected AVX2/AVX512/VNNI quantized kernels, cache/thread/topology policies and source-derived repacking while preserving reduction/rounding/zero/subnormal rules.
- [ ] Measure native/Vulkan tiling, subgroup/vector loads, packing, source-exact fusion/prepared dispatch; gate tensor/MMA/WMMA/integer-dot use by exact arithmetic, not advertised support.
- [ ] Evaluate explicit NativeF32 projection policy only after physical FMA edge tests, all-codec trained vectors and whole-model/cancellation/replay gates; WideF64 stays default meanwhile.
- [ ] Profile then qualify captured graphs/replay, bounded device loops/persistent scheduling, CPU/GPU overlap and exact optional GPU tokenization/detokenization; prepared plans alone are not graph capture.
- [ ] Keep separate LLVM code-generation paths and broader accelerator backends unqualified until independently built and physically tested; accepted native paths use CPP NVRTC/HIPRTC.
- [ ] Qualify optional EXL3/QTIP/trellis/codebook/low-bit derived packs and calibration identity/quality separately from original source semantics. No hidden precision substitution or default steering.
- [ ] Promote only repeated complete-request gains with cold/warm cost, tails, memory, power, source correctness, negative results and qualified capability/version guards.

- [ ] Gate future compiler/driver/libm and fast-arithmetic profiles with scalar fingerprints, physical edge/stress and trained full-logit/state tests. WideF64 is qualified on measured inputs, not a universal IEEE FMA emulation.
- [ ] Qualify real deadline wakeups, concurrent/multi-stream scheduling and actual driver failure/recovery before broader worker claims; queue deadlines currently need scheduling/poll opportunities.
- [ ] Keep the local gfx90c hold. If a healthy/recovered profile is separately authorized, localize retained allocation/H2D/final-sync initialization before changing kernels; natural SIGABRT establishes neither Rust Drop quarantine nor reclaimed storage.
- [ ] Consider read-mostly publication only after representative contention and ownership evidence. If left-right fits, test deterministic dual replay without IO/RNG/admission/state/device effects, one writer, persistent non-Sync readers, short guards without await/load/device work and explicit publish/drain/shutdown. Account for both indexes/logs while sharing one payload; do not reopen the rejected cold-catalog migration.

- [ ] Resolve applicable SYK-011..016 source/derived-quality/LLVM/SLO/pressure/steering choices from the [specialization reference](../../research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md) before that slice; proposed SYK-002..010 are not frozen user approvals. Preserve negative candidates and the default disabled steering policy.
~~~~~

#### distributed-execution

[.agents/plans/distributed-execution/TODO.md](../plans/distributed-execution/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

23Oct architecture reconciliation: [shared execution architecture](../pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md).
Shards and expert placement lower the same semantic program and retain existing
per-device admission/readers/completion. Pin weights separately from mutable
state; no distributed runtime or async expert-cache qualification is claimed.

### Deferred mechanism reconciliation — 21 Oct

Research: [families18–20](../fabric-vnext/PRIOR_ART_AND_REVALIDATION.md).
No new device/peer/transport execution authorized by this research.

- [ ] Evaluate layer, tensor/head, context and expert partitions as independent
  placement choices under source-specific partition algebra. Distributed full
  softmax summaries and recurrent state are different contracts; changed reduction
  or8/16-bit activation wire formats need explicit numerical profiles.
- [ ] Admit shared collective/IPC/RDMA backing, staging, graph and encoded-reader
  ownership through original per-physical-resource ledgers. UMA host-visible
  transfer is not discrete GPUDirect; port ratings/tunnels do not attest throughput.
- [ ] Later MoE EP/replicas/EPLB/communication overlap: preserve logical expert
  source IDs, topology/version guards, old/new migration readers and rank-agreed
  batch/graph/verification shapes. PDL requires actual eligible hardware; DBO is
  not generic one-GPU prefill/decode overlap.
- [ ] Later produced-state P/D/encoder separation and remote prefix hydrate:
  complete hybrid source/profile/tenant/root-frontier handoff, authenticated
  producer/consumer epochs, completion notifications and failure fencing. Heartbeat
  expiry or peer silence cannot reclaim unknown DMA or publish partial roots.
- [ ] Compare placement against local batching and capacity needs using actual
  directional links/host copies/crypto/collectives/stragglers and offered-load
  tails/goodput. Retain two-device/tiny-model and grouped-pipeline negative cases;
  no universal speedup from more ranks or deferred global-service descriptions.

- [ ] Preserve zero-network standalone execution; add capability/transport/placement seams through the same model/task/coordinator/resource authorities.
- [ ] Qualify optional local CPU/GPU/NPU split projection, expert ownership and prefill/decode placement with actual event/memory/power-fabric safety; Stage N is independent of CPU/GPU release.
- [ ] Begin authorized two-node layer-group plus local-state execution and immutable full-state hydration; then evaluate P/D and attention+state versus FFN/expert disaggregation.
- [ ] Extend tensor/head/pipeline/data/context/expert/sequence parallelism and collectives only where exact state partition algebra, source numerics and transport cost support them.
- [ ] Authenticate/version source/state/tenant/session epochs and complete transfers; loss/timeout/stale peers cannot publish partial roots or release unknown in-flight storage.
- [ ] Qualify topology changes only at committed frontiers and compare collocation against fast/slow/tunneled links, including real transfer/copy/crypto cost and fairness.
- [ ] Add a peer/transport/placement without rewriting model, task, coordinator or API; fleet SSH qualification alone is not distributed inference.
~~~~~

#### fabric-vnext-transition

[.agents/plans/fabric-vnext-transition/TODO.md](../plans/fabric-vnext-transition/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

- No remaining functional migration implementation or acceptance work.
- No push/tag/release authorized.
~~~~~

#### fabric-vnext

[.agents/plans/fabric-vnext/TODO.md](../plans/fabric-vnext/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted — execution HOLD

### Phase 0: on next EXPLICIT user resynchronization request only

- [ ] Confirm the user has expressly initiated the **read-only resync/revalidation phase**.
- [ ] Read the full frozen Fabric vNext pack and literal user amendments, then AGENTS.md and current owner plans.
- [ ] Inspect current live HEAD, branch, checkout, recent commits, in-flight agents and true Cargo feature/dependency graph. Protect third-party work.
- [ ] Reconcile current source/architecture docs/active TODOs with historical 26-Oct analysis; classify old path anchors obsolete/new/already done.
- [ ] Reconfirm current in-source model families, generic semantics, numerical policies, physical provider, queues, state publication, resource services and source ownership.
- [ ] Reconfirm current model-neutral engine/SDK/CLI/serving responsibilities and look specifically for newly added server/engine library work.
- [ ] Re-evaluate public zerogravity facade + standalone zerogravity-serving crate + thin CLI against exact new code; revise module names/ownership for simplicity without weakening the newest user decision.
- [ ] Validate distinction among mathematical region, native ModelAssembly and multi-model TaskPipeline; complete-domain state and typed media clocks.
- [ ] Crosswalk every source/design gap with the current active P00–P23 workstreams, including source/quality/physical and model/backend holds.
- [ ] Produce source-grounded diagram, gap table, revised implementation plan, test evidence ledger and explicit remaining decisions. **Stop without coding.**

### Phase 1: separate future implementation authorization required

- [ ] Receive explicit user permission to start implementation after the source-grounded resync.
- [ ] Freeze a reproducible implementation/test baseline without corrupting active work.
- [ ] Introduce minimal generic SemanticProgram/closed-region and prepare/bundle paths from existing ForwardPlan; avoid second IR.
- [ ] Remove family math and source-specific source/ABI recipes from generic core, artifact, GPU and serving implementations.
- [ ] Refactor model family crates and reverse dependencies, no GPU → Qwen/Gemma import.
- [ ] Extract one model-neutral zerogravity-engine or equally enforceable cohesive engine boundary; one TaskCoordinator/StateRoot and physical ResourceArbiter.
- [ ] Provide source-qualified model instance/session/TaskDriver interfaces and cold built-in registration, not model-name switches in runtime.
- [ ] Implement public zerogravity Rust library for ALL functionality (run, inspect, load/pull/cache, admin, device planning, pipelines, metrics and serving).
- [ ] Create independent, embeddable **zerogravity-serving** Rust library for HTTP/OpenAI/Responses/stream/media service protocols and lifecycle; no CLI/model-kernel imports.
- [ ] Make zerogravity-cli ONLY call exported zerogravity library and own args/env/terminal/signal/output.
- [ ] Prove separate library embed and server start/stop, direct run and HTTP share same model/resource/state; strict auth/stream/errors.
- [ ] Prove Qwen3.5 0.8B/2B source-real CPU and selected GPU state/numeric/regression gates survive changes.
- [ ] Add Gemma source-real model through same engine and server without source-specific allocator/HTTP/scheduler branching.
- [ ] Record accepted and failed/unsupported paths per actual profile/driver/model/corpus and explicitly leave unrun hardware cases open.

### Phase 2: high-performance and model breadth after foundation gates

- [ ] Persistent GPU slots, incremental row metadata, actual async bounded step submission and retirement.
- [ ] Native source-qualified continuous batching, real temporal prefill/decode overlap and fairness/ageing.
- [ ] Paged and complete-domain hybrid state/COW/prefix checkpoint reconciliation including sparse and recurrent state.
- [ ] Region fusion/capture/device-native feedback; optional speculation and draft/target full state semantics.
- [ ] Unified physical residency and SSD streaming on one source identity with byte-budgeted cache and real completion.
- [ ] Qwen3.8 27B exact source/CPU/selected GPU, Gemma E2B→26B-A4B→31B independent functionality; then richer sparse/quant targets.
- [ ] First real non-token task and multi-model typed pipeline via same public library/engine/serving.
- [ ] Qualified CPU+GPU+NPU, local split and authorized remote region workers only with actual source/state/physical/latency proof.
- [ ] Matched vLLM/llama.cpp complete-request/quality/TTFT/ITL/P95/goodput/memory/energy benchmarks and negative findings.
- [ ] Minimality/extension drills for new model, novel stateful op, backend, task, transport with measured shared source change radius.
- [ ] Consolidate normative docs/public whitepaper/current status after actual implementation acceptance.
~~~~~

#### memory-and-streaming

[.agents/plans/memory-and-streaming/TODO.md](../plans/memory-and-streaming/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

### Elastic context and residency — 28 Nov

User-approved [design](ELASTIC_CONTEXT_AND_RESIDENCY.md), reconciled with the
[SDK/MCP resource contract](../programmable-service/API_AND_PROTOCOLS.md#45-resource-policy-and-cache-control).
Existing CUDA paged/COW and HIP/CUDA retirement evidence retains its scope;
elastic admission, direct paged attention and tiered live parking remain open.
F1/F2/F3 establish current supported contracts, then one common memory/scheduling
owner and independent native backend consumers. Integrated elasticity needs
the common core plus its backend, not every backend or MCP.

- [ ] Common logical context, unique physical backing and unused guaranteed/
  progress/prepaid credit in the original arbiter/pools. Child quotas subdivide
  parents; UMA and shared pages count once. Preserve StateRoot/completion and
  qualified contiguous paths. No second allocator or resource registry.
- [ ] Dynamic growth and batch checkout/rollback, bounded metadata, real idle
  trim and parent-credit adjustment after retirement. Keep logical eviction,
  charged idle, pinned and actually freed backing distinct. Preserve guaranteed/
  progress credit through lower-cap drain; enforce a completion/reclaim/explicit
  elastic-exhaustion exit rather than relying on a one-step margin. Demonstrate
  short requests at large logical limits avoid max-context backing per session.
- [ ] Common per-domain page bindings and operation demand, typed fixed
  recurrent/conv state, complete-domain prefix/COW and direct native consumers.
  Coordinate kernel work with serving; each backend qualifies independently.
  Bound table/append CPU and metadata cost as well as payload/staging. Existing
  contiguous/gather paths remain separately admitted and observable.
- [ ] Resource inspection, advisory estimate, desired/applied policy generation
  and bounded maintenance through existing Service/SDK/MCP/UI operations. Native
  fair scheduling uses bounded queue/session/step admission and real demand;
  no agent calls in dispatch. Qualify mixed-context goodput/capacity, age/fairness,
  guarantees, cancellation/reload/quota changes and actual final retirement as
  coherent serving batches, reusing unchanged evidence.
- [ ] Configurable tiered state cache: local RAM/SSD first, optional remote
  providers through real cold IO consumers. Portable descriptors bind fresh live
  owners; immutable extents precede complete-manifest publication. Admit source/
  destination/staging peak and queued bytes, retain shared transfer ownership,
  recheck generations/revocation and physically trim backing after readers retire.
  Current whole-checkpoint codecs do not establish bounded page/domain spill.
  Prefix cache is dispensable; live parking needs PS-S full continuation and
  sufficient retained/durable copies. Qualify local spill, then applicable live
  parking/remote consumers without gating resident parity. See [tiering](ELASTIC_CONTEXT_AND_RESIDENCY.md#5-tiered-state-cache-and-configurable-storage-providers).

### Qwen long-context fit boundary — 27 Oct

- [x] The current CUDA admission/storage choice is now re-derived from the **same
  helper the loader uses**, exposed host-only as
  `ResidentModel::cuda_forward_source_preflight`; no parallel estimator remains.
  Under active1/cohort_width0/provider4608MiB at32K:0.8B is Resident with
  source_weight=1,503,789,056B and total admission=3,427,684,813B;2B is Streamed with
  source_weight=3,762,552,832B, resident_weight=0 and total admission=1,925,110,221B.
  Both use4 roots of422,854,656B and11,736B runtime reserve. This supersedes the28Oct
  fully-resident2B32K refusal arithmetic and makes the current storage decision
  inspectable for future models without device allocation.
- [~] Physically qualify each admitted context independently. Preserve current
  F32/F32/BF16 two-root semantics; never change precision/source/root semantics merely
  to make a cell fit. Public CUDA serving passes4K/8K/16K for both0.8B and2B with exact
  replay/frontiers and clean retirement;1K/2K separately retain all42/finite-state
  qualification.32K now has split status. The exact direct optimized0.8B32K
  retained qualifier has one full current-path pass in185.18s with exact replay,
  independent sessions, exact producer frontiers and clean shutdown. The next identical
  direct trace run was externally SIGKILLed at~80.7s after >60s of execution. Thus
  0.8B32K model capability is positively established once.2B32K public load succeeds and
  is now localized to a real long-context response deadline rather than infrastructure:
  current matched optimized runs survive normally to the retained SDK's600s
  first-response timeout (~616–617s total) without SIGKILL. Do not treat this as
  VRAM/admission failure. Simple partial-resident source placement (~2.9GiB resident),
  state-path-first pack ordering and a16MiB serial source page did not materially move
  the timeout, so those experimental production changes were removed. The obsolete
  CUDA-forward attention reserve is now removed from the real admission/ownership graph:
  the selected tile-local kernel uses no global scratch, saving138,428,516B at32K. This
  makes the low-level two-root2B32K inventory fully resident. Public active1 still
  retains four **logical** lifecycle roots, but the paged-state inventory now stops
  preallocating unreachable duplicate KV pages: active current roots own complete page
  sets while snapshots/displaced/Pending candidates share immutable prefixes and reserve
  only bounded divergent COW/appended pages. This preserves lifecycle authority and makes
  explicit paged2B32K fully weight-resident. Same-capacity1024-token public A/B improves
  283.22→28.56s, and full32766-token paged serving passes in224.80s. The21 Nov generic
  smart-config layer supersedes the fixed Contiguous default: canonical `QwenCuda` uses
  Enabled mode and Auto selects Paged64/64 when it preserves weight residency, while user
  values still win per knob. Final CUDA admission independently re-observes free VRAM from
  the original actor and clamps the provider envelope before allocation.
- [~] Preserve complete recurrent/conv/KV state history, chunk continuation,
  cancellation/quarantine and readback owners at512/1K/2K/4K/8K/16K, then32K.
  Public4K/8K/16K execution proves the current chunk-continuation/serving path;0.8B32K
  has one full retained public-SDK pass and2B32K now passes the full32766-token retained
  cell under explicit Paged64/64 in224.80s. Canonical default2B32K/1024 also physically
  Auto-selects that paged policy and passes through the live actor-side VRAM clamp. The
  independent populated all42 archive is absent on L5, so32K **numerical** closure remains
  open; use the retained32768 qualifier and current smart/storage policy rather than
  adding another context fixture or restoring the obsolete refusal assumption.

23Oct allocation/boundary adoption: [shared pools, layouts and transfer APIs](../cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md).
Two independent source audits are reconciled there; implementation remains open.

- [~] Bounded completed-root backing reuse is adopted in the shared resident layer.
  `ResidentPool`/`BackingPlane` retain one charged physical allocation while every
  checkout receives fresh `BufferLeaseId`/allocation generations. `ResidentReadback`
  and `ResidentReady` retain the checked-out lease/use; a set returns idle only after
  the device ledger proves every backing view idle. Failed/unknown retirement poisons
  the use and fences/quarantines instead of reusing it. CUDA-forward/HIP source
  sessions install this pool through `install_window_root_pool`. Remaining work in
  this roadmap item is the broader authenticated transfer-slot/ring and physical-
  backing identity adoption across source/staging paths; do not add another root pool.

### Mechanism adoption — 21 Oct follow-up

Source comparison: [families09–13](../fabric-vnext/PRIOR_ART_AND_REVALIDATION.md).
The following extends existing owners; source-byte qualification is not inference.

- [~] The first CUDA-forward source-page transfer cleanup now uses the existing
  **owned authenticated window** boundary directly. `TensorWindow` remains the exact
  source/cache/authentication owner and already carries the real `TransferStaging` lease;
  CUDA wraps only that owner in an `Arc`, installs it in the page's existing pending state
  before enqueue, and the original actor reuses its generic bounded owned-window H2D
  primitive. The existing page+consumer `sync_buffers` checkpoint is still the only serial
  reuse boundary. No payload `Vec`, second `Bytes`, CUDA pinned staging allocation, new pool
  or new retirement ring exists on this path; HIP/non-CUDA serial representation remains
  unchanged by cfg. The earlier `b839920` source-side pinned experiment is superseded: the
  CubeCL pinned `Bytes` controller has no cheap `duplicate`, so `bytes.clone()` deep-copied
  to Native and the generic writer then staged to pinned again. A cache-promotion variant
  (41.00s) and moving the pinned `Bytes` directly into the writer/drop-queue lifetime
  (44.88s) were both rejected against the same 2B/32K Contiguous/Streamed prompt48 cell.
  The final retained-owner actor upload passes that exact cell at **38.46s**, versus39.36s
  at `b839920` (~2.3% faster), with exact replay/frontiers, independent sessions and clean
  shutdown. The earlier direct SSD→pinned/cache-bypass prototype remains rejected at41.77s.
  The next simple overlap attempt is now rejected too: generalizing the existing two-slot
  retirement ring to CUDA while keeping one device page/same stream passed strict checks,
  but matched same-tree Contiguous/Streamed2B32K/prompt48 measured **38.323s serial vs
  39.281s ring** (~2.5% slower). The Qwen consumer/selector and temporary Contiguous policy
  switch were removed; an Auto control at24.267s chose paged state + resident weights and did
  not exercise this fallback. Keep the reusable mechanism: CUDA `OwnedCudaEvent` and HIP
  `OwnedHipTransferRetirement` directly implement `RetirementMark`; the zero-cost
  `CudaTransferRetirementRing<Owner>` / `HipTransferRetirementRing<Owner>` aliases reuse the
  existing generic bounded ring with no wrapper allocation or model policy. These dormant
  primitives are available to Gemma, larger streamed models, other CUDA/HIP devices or
  workload shapes that can separately prove exact ownership/admission and a measured benefit. Do not re-enable the
  rejected Qwen one-page selector merely because the primitive exists. A future second device
  page or copy stream still needs separate physical admission and a real workload case that
  requires streamed weights. No benchmark fixture/evidence pin was added. Direct/async source
  IO remains future work only if it composes with the verified cache/miss policy instead of
  bypassing it.
- [~] **25 Nov matrix window/transfer follow-up:** `7b36a879` and
  `0342e103` share authenticated window row validation, original owned CUDA
  H2D for cold packing, and the existing streamed pending/reuse checkpoint;
  resident access is direct, HIP retains its actual event retirement ring.
  Portable serial staging has an admitted copy/bounce bound. No new page
  allocator or cache. `fdfb467f` real Qwen 0.8B resident/streamed exact
  B1 full logits/all42 and native B4 tokens/scores/all42, streamed
  cancel/discard/retry, SDK C1 and native HIP regressions pass. Fresh
  compiler contexts avoid the cumulative PTX limit hit in the first
  combined comparison; do not raise the budget.
- [x] **25 Nov parameter materialization/retirement:** 687d9a24/06df027f/
  43928332/f4e09428 share authenticated complete parameters, exact storage policies
  and admitted staging via the original initialization. Retain sealed
  descriptor authority, retire raw/conversion backing only after actual
  completion, quarantine on uncertainty. Portable logical Write/shared
  Bytes handles padded views; native full-allocation matrix/page upload
  remains strict. L5 actual cold-ready/shutdown host staging baseline and
  resident/streamed exact B1/B4/all42 pass. X2 HIP V2 C1/C8 replay/
  retirement, artifact 30/30 and conversion 3/3 pass.
  X2 HIP portable typed slice 1024/2048 matches existing CPU/PyTorch
  references and original retirement (test-only typed refusal correction).
  Full isolated gate: 2393 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.
  Broader IO/cache/eviction and unknown-work recovery remain open.
- [~] Canonical physical buffer identity now exists in the model-neutral device
  ledger. `DeviceBufferIdentity` is an opaque process-local **ledger namespace +
  allocation owner + exact byte range**: direct allocations are owned by their original
  lease allocation, while pooled/aliased views name the retained `DeviceBackingId`.
  The non-wrapping ledger namespace prevents identical local lease/backing counters from
  separate resident services from comparing equal. Equality/`same_allocation`/`overlaps`
  therefore describe real storage rather than hashes, chunk coordinates or backend
  handles. `DeviceEventLedger::buffer_identity` is the sole public constructor, and
  production overlapping-alias admission now uses the same identity semantics. The first
  resident consumer is the source-page immutable-cache/output alias guard: both HIP and
  CUDA paths validate all outputs through shared `ResidentService::overlaps_any`, which
  checks service ownership and performs one ledger lock with no heap allocation or
  per-lease identity field. The same primitive now replaces backend-handle range checks in
  the native B4 embedding preparation path for output/table/status and feedback aliases;
  its four-packet diagnostic pairwise check simply reuses `overlaps_any`. The production
  CUDA-forward body now has the first **prepared-set** consumer too: shared
  `ResidentService::pairwise_disjoint` validates the complete deduplicated resident lease
  set under one ledger lock before binding, while `BufferRange`/`OwnedRanges` remain only
  for their legitimate kernel-handle geometry role. The prepared streamed BF16 vocabulary
  head now reuses that same helper for its weight-staging/input/output lease triple, so
  distinct logical lease IDs cannot hide overlapping physical backing before the existing
  two-slot authenticated retirement ring starts. The ring, source-owner lifetime and
  same-stream overwrite/retirement protocol are unchanged; no second transfer abstraction
  was added. The production HIP resident-text path now uses the same authority too:
  cold workspace owners are pairwise ledger-checked once, while per-request root binding
  uses a one-lock incremental disjointness check against that already-validated workspace
  plus earlier new roots. This preserves the old O(root*workspace + root²) validation shape
  instead of rechecking workspace² on every token, and keeps exact handle ranges only for
  execution-view length/binding geometry. The helpers allocate nothing internally and cache
  no identity into leases. HIP source/public composition checks and the two existing host
  source-admission tests pass; X2 physical execution remains environment-gated. Existing B8
  public-SDK Contiguous/Paged execution remains exact/clean, and the retained 0.8B
  context1024/prompt48 public-SDK replay cell passes again after the shared helper refactor
  with exact tokens/frontiers, independent sessions and clean shutdown. No new alias fixture
  was added. Six backing-ledger tests cover cross-ledger separation, direct-vs-backed
  identity, exact offsets/ranges, overlap/disjoint aliases, continuous charge, cancellation
  and unknown fencing. Remaining adoption is to query this identity only where additional
  graph views or transfer consumers actually need it, without mandatory hot-path bookkeeping.
  Encoded/captured/queued readers still remain part of the broader retirement work.
- [ ] Add measured lifetime-aware scratch reuse/phase lending only when no live
  root, graph, transfer or reader needs the range. Price borrowed capacity,
  old/new COW copies and following decode residency; do not import a hidden arena.
- [ ] Protect demand/decode hotsets from transient prefill and unused predicted
  reads; compare protected segmented/recency/frequency policies under topic shifts.
  Different source codecs use byte-size classes under one cap. Cache policy may
  change residency, never source routing, expert count or arithmetic silently.
- [ ] Separate known source lookup IDs, dense next-layer windows, produced-state
  restore and predicted expert prefetch, while sharing fair bounded IO/host/device
  admission. Optional direct/async IO retains the same hash/short-read/cancel
  contract. A fully resident path performs no mandatory cache-miss bookkeeping.
- [~] Common-frontier prefix reconciliation is now implemented model-neutrally in
  `zerogravity-engine::state_cache`: `PrefixDomainCheckpoint` supplies each required
  domain's retained-through frontier and zero-based checkpoint alignment, and
  `reconcile_prefix_frontier` returns the largest request-bounded frontier legal for
  every domain. The hot check is allocation-free O(domains), uses an overflow-safe
  bounded LCM and returns0 when no nonempty common aligned checkpoint exists. Exact
  partial-tail COW is **already closed by the existing paged-state path**, not by this
  frontier algebra: `share_prefix` retains an immutable physical tail page with a narrowed
  valid extent; `fork_for_append` transactionally allocates a fresh page and emits a
  source→target copy for exactly the valid tail; the append plan pins both handles, the
  resident submission clones those Read/Write leases until physical completion, and only
  Ready candidate pages can enter the atomic root/domain swap. Displaced domains drop only
  after the new root commits. Existing physical materialization/boundary/source-fork
  qualifiers prove fresh generations, immutable source bytes, exact partial-tail copy,
  zero inactive tail and complete retirement. Do not add a second COW owner abstraction.
  Approximate truncated replay and moved-message reuse stay outside exact mode.
- [ ] For dense27B, compare layer-major/row-cohort source-window reuse against
  extra activation spill, retained states, IO amplification and fair decode
  progress. First correct execution may itself require streaming; no full-resident
  runtime is assumed feasible under the declared5GiB target.

- [ ] **Next SSD source execution:** integrate accepted original-index
  owned windows and an async I/O/readiness model with
  original CPU/GPU TensorSource and BufferLease, cancellation,
  cache/eviction/ABA and independently trained full-logit/StateRoot
  parity on real large weights.

- [ ] Shared one-process pipeline residency: source-exact immutable
  model/component buffers, per-session private StateRoots, one
  ResourceArbiter (UMA/GPU/RAM/SSD and device queue), cross-model
  lease/zero-copy only when physical placement, codec and lifetime
  permit it. Do not replicate weights per route or release a
  GPU buffer before actual completion/quarantine retirement.
- [ ] Prioritize Qwen3.5 2B resident then Qwen3.8 27B SSD
  streaming and Gemma4 E2B/26B/31B, then sparse Qwen Flash-Next
  learned 51B n-gram bank and 4B MTP head placements. Compare
  source-real logits, resident/streamed StateRoot, cold/warm
  TTFT/ITL, I/O/read amplification and throughput with full
  physical/cancel/error gates; live audio's soft deadline may
  demand resident codecs and refuse cold SSD layouts.

- [~] Host scopes share one original physical backing constraint
  (cbd2c119/197c2e26); all host lease admissions/retirements/partitions use
  the same arbiter. First observed ceiling and later known cgroup constraint
  separate; actual source/control/context cold fit, no hot OS polling.
  Qualified HIP intersects driver/local VRAM without summing host/GTT.
  Real CUDA and HIP source regressions pass; initial lifetime-upper-as-growth
  check corrected without weakening logical bound. Remaining direct/legacy
  unadmitted owners, general UMA backing alias mapping and non-Linux/OS
  hard limits still need qualified consumers. a6548863 shares
  original Linux HIP preadmission with the ordinary portable owner and
  guarded exact-adapter Vulkan local fit; same declared physical placement
  does not establish common backing or zero-copy. Actual portable HIP/Vulkan
  two-source healthy/unknown and peer refusal/retry pass.
  3b5a520d/fc38db03/e1decff5 close bounded named Linux Vulkan original
  service reuse and local fit; actual cold peer refusal/raced/warm reuse
  and independent envelope retirement. ce83cc18 exposes actual retained
  capture/cache/pin/accepted replay facts without another backing owner;
  original retirement/unknown retention remains authoritative.
  14bbbd48/5d952364/5a7535e7 qualify exact coherent Vulkan host producer
  on original managed backing/range; synchronous borrowed copy under
  exclusive Write and actual prior barrier, original Ready, no second
  charge. Actual GPU full/subrange/neighbor consumption and retirement,
  foreign/extent/duplicate/HIP refusal. General device-write host reads,
  foreign imports and aggregate UMA capacity remain unqualified.
- [ ] **Paged hybrid state allocator:** extend original leases/StateRoot with
  finite page pools/block tables, generations, valid tails, charged metadata
  and peak COW/candidate memory. Retain a qualified contiguous policy and typed
  recurrent/conv checkpoints. Pin encoded/captured/queued/in-flight readers;
  reclaim only after real completion, preserving cancellation/quarantine.
  Design and physical acceptance: [batching/paged state](../serving-and-speculation/BATCHING_AND_PAGED_STATE.md#paged-state-allocator--memory-plan).
  Signed `0027c28` lands the logical-only shared block-table/COW planner:
  exact source/numerical/domain/layout + semantic page/unit compatibility,
  immutable full-page sharing, partial-tail COW, transactional allocation
  refusal and copy/write owner pinning. It deliberately owns no device allocator
  or Ready/root authority. Signed `54340a6` now binds it to a finite
  `ResidentPagePool` over existing `ResidentPool`/`ResidentLease` physical
  backing/generation/event/quarantine ownership. The CUDA physical qualifier
  passes finite pressure, fresh reuse generation, fork/read pinning, completed
  GPU readback reuse and submitted-unknown fencing/quarantine that diagnostic
  sync cannot reclaim. Signed `1eb6e0f` adds actual COW materialization under
  those original leases/events: fresh-page zero, partial-tail device copy and
  append H2D ranges physically pass page2048/unit512 with valid[2048,512],
  immutable source, zero inactive tail and complete retirement. Model KV
  block-table lowering remains open; recurrent/conv domains remain typed
  contiguous checkpoints. Signed `3ac2059` adds a typed paired K/V paged-domain
  representation and bounded gather-to-contiguous adapter. RTX3060 frontiers3/4/5
  around a four-token page match exact contiguous K/V bytes under a four-page
  peak cap, including boundary COW, full-page sharing/backing reuse, immutable
  parents, zero tails, capacity refusal and final release. At `3ac2059` it was
  not yet selected by `ResidentSession::Domain`. Signed `dc6a188` adds transient typed K/V
  staging plus device-to-device scatter from the unchanged contiguous candidate
  ABI into private pages. Physical prior3->candidate4 stays under one original
  flight, does gather2/prefix-copy2/scatter-COW2/scatter-append2 with no host
  readback after input, preserves the parent and retires all pages. Session
  integration and full-model parity remain the next allocator/COW gate. Signed
  `53336b3` adds the canonical paged-KV `Domain` representation and the exact
  original root-swap helper used by single-session commit; physical roots0->3->4
  publish with initialized page ownership, exact displaced parents and full
  retirement. Production ordinary sessions still select contiguous KV. Admission
  review rejects a separate full prior+candidate staging pair on top of paged
  state because that becomes a third state-sized envelope at full context.
  Signed `ef9e4d4` adds the ordinary KvInPlace execution contract: exact fresh
  prior/candidate staging alias, no zero/prefix-copy preparation, physical
  prefix/new-row/tail exactness and clean retirement. Next split ordinary root
  storage into admitted vector/page/staging pools, allow only exact initialized
  current-root full pages as inherited Ready state, and add paged snapshot/read/
  restore before selecting the production session route. Signed `93468b1`
  closes those semantic gates: paged partial/full snapshot +4->3->4 restore pass;
  Ready requires only new/COW page Writes and proves2 inherited full pages at
  4->5. A pure hybrid inventory plan now proves vector/staging/page maxima stay
  inside the old root byte envelope and rejects insufficient fork headroom.
  Signed `cb57e1d` constructs the real Vector/staging/page pool owner and
  verified-source installer. Physical4-vector-root +1-staging +24-page maximum
  equals the old67584-byte envelope exactly, reuses all idle backing and retires
  to resident0. Initial hybrid roots are zeroed Vector + empty paged KV; candidate
  allocation still refuses without the current root. Signed `b9b04aa` wires
  current-root-aware candidate execution: Vector candidate + one staging set +
  per-KV paged append under one exact submission, gather before the ordinary body,
  scatter after, Ready only for Vector/fresh-COW outputs and paged Domain creation
  after completion. Physical one-Vector/two-KV base3->4 is exact with gather4/
  scatter8, five Ready outputs, exact continuation/tails and final resident0.
  Signed `1413f72` adds the explicit low-level source policy while production
  registration stays Contiguous. Paged policy installs the accepted hybrid pools
  only for explicit page_tokens/max_append_tokens, enforces B1 and append bounds,
  and has an original-HF Contiguous-vs-Paged full-vocab/all42 page-boundary
  differential. The real L5 managed cache now contains approved0.8B/2B snapshots;
  original0.8B page4/append4 passes full-vocab/all42 at3/4/5/9.
  Signed `398e446` adds the matching paged B1 lifecycle target:
  prelaunch cancel, abandoned Ready, cancel-after-Ready discard, page-boundary
  commits, exact all42 restore and shutdown. Signed `3041457` corrects restore
  qualification to fresh root/epoch publication at the saved frontier.
  Cold-paged0.8B lifecycle is accepted by retained exit0 dotlink job
  `9feb1394...` with `contiguous_warmup=false`, exact lifecycle/all42 and
  shutdown. Signed `e6aac53` leaves the qualifier cold-only. Other null-exit
  attempts are signalled-Bubblewrap infrastructure events with zero cgroup
  OOM/pids and no observed dotlink restart/poll-failure evidence, not model
  failures. Deployed dotlink v0.17.3 records a signalled child as
  `Completed + exit_code=null + success=false` via `ExitStatus::code()==None`;
  main's richer signal enum is not deployed. A direct no-inner-supervisor run
  still reproduced null exit. Dotlink v0.17.4 follow-up corrects the earlier
  quiet-job interpretation: every connector-initiated stop is now logged, and
  the relevant window contains only an explicit `job_cancel`; a silent long
  sleep survived until cancellation. Earlier SIGKILL9s therefore belong to the
  surrounding harness/orchestration layer, not a dotlink quiet-job watchdog.
  With a heartbeat sidecar used only as harness plumbing and a foreground model,
  original2B
  page4/append4 is accepted: `38c1f321...` differential exits0 in703.17s with
  full-vocab/all42 exact at3/4/5/9; `744f36fd...` cold lifecycle exits0 in
  438.18s with exact cancel/abandon/restore/all42/shutdown. Signed `6b920a0`
  owns the native-GPU harness repair: reuse existing Bubblewrap user/PID
  isolation, seccomp-deny socket/io_uring creation when Bubblewrap networking is
  shared, retain outer user+net unshare otherwise, expose `--isolation-info`,
  and require `--require-private-network` for loopback callers. Signed `4688cba`
  adds recognition of an already-entered child netns only when self is loopback-only,
  PID1's network view differs and no socket FDs are inherited.31/31 harness tests
  plus real child-net loopback+CUDA smoke pass. Direct shared-net L5 still refuses;
  an explicit `bwrap --unshare-net --bind / / --dev-bind /dev /dev --` wrapper can
  supply the required private loopback namespace. Both small approved models clear source-real paged B1
  state/lifecycle. **19 Nov original0.8B also clears true in-flight cancellation:**
  a real post-enqueue/pre-Ready launch cut proves Vector/staging/page ownership is
  held until known physical completion, cancellation retirement creates no Ready
  or initialized candidate Write, committed root/all42 stay exact, pool occupancy
  returns exactly, replay continues and shutdown is clean. A deliberate submitted
  future drop proves the existing fail-safe unknown path fences the service and
  quarantines the pending event,396 handles and completion owners without pool
  reuse or root publication. Two externally SIGKILLed attempts remain incomplete;
  the terminal known/unknown runs pass. **19 Nov high-level selection is now
  explicit but still non-default at the19 Nov checkpoint:** `QwenCudaWithStatePolicy`
  carries public `QwenCudaStatePolicy::Paged`; the21 Nov smart-config layer supersedes
  the fixed Contiguous default while retaining this API as a user override. The
  `page_tokens` remains explicit. Native rows4/8 now share the same Hybrid pool
  and per-lane candidate abstraction: paged gather/body/scatter stays under the
  original cohort submission and only actual fresh/COW outputs can become Ready.
  Contiguous B8 keeps its existing optimized KV transition; paged uses the simple
  already-qualified `KvInPlace` append path. Focused selector/policy, strict clippy
  and serving-composition checks pass. The compact original0.8B native transport
  parity cell is now terminal-green for B2/B4/B8 prefill/decode/all42 (306.84s,
  clean shutdown); two earlier external-SIGKILL attempts remain incomplete only.
  Public SDK is also terminal-green with8 concurrent page-boundary requests,
  native B8 on both Contiguous/Paged, exact returned IDs and clean shutdown
  (340.78s). Public HTTP now passes the same workload under the proven child-private
  netns: native B8 on both, exact IDs, clean shutdown in358.07s. Prefix reuse and
  overlap are still later.
- [ ] **Complete-domain prefix reuse/COW:** the first physical fork substrate is
  accepted. `ResidentSession::fork_shared_prefix` seeds only a fresh destination,
  validates same source/service/capacity/all domains and publishes cloned immutable
  owners under the destination's own replacement root; resident-text usage additionally
  requires the same resident model. Original0.8B paged page4 prefix3 -> fork ->
  append1 matches independent replay for full logits/all42, keeps the cached snapshot
  immutable and retires cleanly in179.13s. No replay/readback/copy occurs at fork.
  The bounded lookup/eviction substrate is now implemented in the engine:
  `2df8cbb3` supersedes numeric compatibility placeholders:
  `PrefixCompatibility<K>` binds the actual typed prepared state key and sharing
  scope; `PrefixCache<U,T,K>` keeps exact units + immutable `Arc` payloads under
  entry/weight caps, does allocation-free greatest-prefix/newest-tie lookup, refreshes
  duplicates and evicts FIFO. It creates no restore authority. **Explicit scoped
  worker integration is now accepted:** nonzero `PrefixSharingScope` travels beside
  the admitted request; ordinary requests stay isolated, explicit SDK calls opt in.
  Restore is allowed only into a fresh executor state and must match its actual
  frontier; cache insertion happens only after committed state-only prompt progress.
  Qwen enables retention only for paged state, with model-local `active` entry and
  `active*context` semantic-token bounds. Original0.8B page4/max_append64 prompt65
  physically proves65 warm /1 same-scope /65 different-scope model-token work,
  identical generated ID and clean retirement in172.98s. The first run exposed and
  fixed cache-before-resident retirement ordering. Trusted server-side HTTP scope
  injection is now accepted: one `ServerBuilder` scope is fixed by the embedding
  application, absent from the wire format, and unaware services fail closed. The
  physical original0.8B prompt65 HTTP proof records65 warm /1 same scope /65 different
  server scope with exact output ID and clean shutdown in171.97s. **Actual FIFO/
  weight eviction with live snapshot owners and explicit stale-scope cache invalidation
  is now accepted.** `invalidate_prefix_scope` is the trusted retained-cache purge and
  reports exact removed entry/weight totals; it does not cancel already-admitted
  work. Stop/drain stale-scope admission first; server stop/scope switch alone does
  not purge.
  Qwen uses `2*active` entries and `active*context` semantic weight. Physical active1
  page4/max_append64 proves prefix64 FIFO oldest miss/newer hit, purge2/128 + invalidated
  scope miss, and independent512-weight pressure: prefix320 hit1 while evicted prefix256
  makes prompt257 replay257; final purge2/448, repeat purge0, clean shutdown in
 179.12s. **Externally imposed resident page-pool pressure is now accepted:** a
  qualification-only owner pins real pages from the same finite pool around a cached
  prefix64. Original0.8B page4/max_append64 holds5952 pages, fills6144/6144, gets
  prelaunch Capacity without root mutation or vector/staging leakage, then after
  release reproduces the complete baseline logits exactly and retires all pages
  before clean shutdown in168.51s. One startup SIGTERM attempt is incomplete only.
  Minimal production diagnostics expose current prefix-cache occupancy/bounds and
  paged-pool allocated/idle/occupied/max/page-byte values. No cumulative hot-path
  pressure counters were added. External host/device OOM and future multi-checkpoint
  domain sets remain outside this checkpoint.
  **25 Nov typed compatibility/admission follow-up accepted (`2df8cbb3`):**
  original resident service/plan/source/geometry/numerical/port/storage identity
  is shared by snapshots and sessions; independent preparations cannot reuse state.
  Restore/fork validate source/service/capacity/complete-domain/lease generations
  and paged logical frontiers and publish through the same root swap. State-only
  lookup excludes the last token (prompt64 against cached64 replays64, correct
  output). Admit cache backing before native prep; bound retained token arrays
  plus one incoming prefix; charge actual variable cloned snapshot metadata
  alongside existing control allowance. Drop cache and backing before resident
  retirement. Physical fork/restore, paged/contiguous B1, scoped reuse/eviction/
  exact-length/HTTP and native HIP regressions pass. No new portable persistence
  or cross-owner/provider restore. Missing recurrent state still requires an
  earlier complete checkpoint/recompute, never a KV-only full hit. Exact gates and serving owner:
  [prefix design](../serving-and-speculation/BATCHING_AND_PAGED_STATE.md#complete-domain-prefix-reuse-and-cow--memory-plan).
- [x] Bounded explicit native GGUF CPU committed persistence (1d5c4ada):
  optional state-checkpoint, source-derived compatibility and exact v2
  extent/SHA256, original diagnostic v1 body, same-directory atomic IO,
  original host import lease retained until last immutable reader and
  SessionAuthority replacement. Actual 0.8B/2B fresh-allocation exact
  continuation, corruption/wrong-model/budget/stale-draft refusal and
  final reader retirement. No prompt history, sampler or prefix grant.
  Diagnostic typed F32 contiguous import compile compatibility restored at
  35629e6c; non-F32/paged import refuses, no new physical qualification.
- [x] Bounded native HIP V2 contiguous F32 committed persistence
  (804d4882/d9b25205): original static source revision, exact prepared
  compatibility, committed snapshot, bounded file and native-plane decode,
  original host workspace/root pool/Ready/SessionAuthority; real HF 0.8B
  same/fresh-process exact all domains/full-vocab continuation, corrupt/
  stale refusal, known retirement and actual unknown upload retention/fence.
- [ ] Extend to other qualified resident layouts/providers and general
  compatibility/security/tenant store UX, disk capacity and
  restore-versus-recompute. Diagnostic portable checkpoints are not
  product cross-provider persistence.
- [ ] Add immutable source extents and bounded coalesced IO/materialization with stable logical tensor identity, genuine copy readiness and original IO/device reader leases.
- [ ] Protect encoded-but-unsubmitted/captured expert reads and generation ABA; support mixed-codec expert size classes under one byte cap, source-exact routing and hot-cache preservation.
- [ ] Add bounded PLE/Engram lookup rows and separately governed disk state/media tiers; fully resident execution must incur no mandatory IO or host cache dispatch.
- [ ] Test source-exact resident/streamed parity, short/corrupt IO, cancellation, safe victim refusal, SSD QoS and actual physical lifetime before eviction/free-space claims.
- [ ] Optional direct/async/platform IO needs equivalent semantics and explicit support; large memory-pressure/SSD experiments require approved hardware/source scope.

- [ ] Distinguish logical envelope retirement from driver allocator pages/pools, fragmentation, cross-process use and actual OS release. Driver VRAM/GTT usage/max counters are not reservations or immediately free bytes.
- [ ] Prove trusted teardown/recovery before reclaiming unknown-work handles or clearing a fence. Diagnostic service sync/readback permits inspection/exit only and cannot synthesize Ready, retire unknown events or authorize reuse.
~~~~~

#### model-acquisition

[.agents/plans/model-acquisition/TODO.md](../plans/model-acquisition/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

- [x] Provider-first native discovery: named HF/GitHub/local instances in
  the original active configuration, curated and scoped repository
  observations, HF opaque continuation cursor and GitHub numbered pages,
  local directory pagination, direct repository URLs/locators, original
  candidate/closure resolver and metadata-only acquisition previews. Typed
  observations and mutations share the current control owner with CLI/TUI/Web.
  Live HF search (30 rows, second page), GitHub search (30 rows), direct
  Qwen repository (13 files, immutable revision), original file-closure
  preview and CLI source CRUD passed without payload acquisition. Scoped
  local fixtures and stale Web source-edit refusal passed. No new store,
  credential policy, model qualification, dependencies or service owner.
  Disable/removal changes only source configuration; cache and loaded
  model identities are unchanged. The native TUI config editor manages
  local roots, Web source controls cannot grant new filesystem roots.
- [ ] Extend provider discovery beyond HF, GitHub repository trees and
  immediate local folders: release-asset browsing, recursive/component
  sources and object/OCI/ModelScope adapters where their actual discovery
  capabilities permit. Existing explicit acquisition routes remain.
  Preserve the separation of discovery/selection/immutable acquisition
  and execution. Fold the typed discovery operations into Service/Client
  during the scheduled PS-F1 work; this slice does not implement PS-F1.

- [ ] Extend advanced forced interactive/JSONL and aggregate component
  control over independently published original receipts; keep exact
  provider refusal and cancellation semantics.

- [ ] Canonical source-pull execution order (18 Oct decision): Qwen3.5 .8B/
  2B, Qwen3.8 27B; Gemma4 E2B/26B-A4B/31B, each exact chosen GGUF
  quants or indexed original safetensors; QwenImage2.1 original
  Diffusers components; Qwen3 TTS/ASR; Whisper; NVIDIA Canary and
  NeMo Parakeet; Qwen3.8 Flash-Next original plus separately sourced
  Q2/~3.5-bpw/Q4 quants and independently verified MTP/n-gram
  embedding banks. Do not guess literal Q3.5 quant tags or conflate
  runtime speculative n-gram with trained n-gram checkpoint tensors.
  Implement exact typed presets/component assembly and run real
  metadata-only then authorized actual payload/sidecar/checksum
  publication gates. DeepSeek V4.1 Flash and GLM5.3 Flash have an
  explicit NO PAYLOAD download hold; prepare metadata pipeline only.
- [ ] Extend the new bounded HF/GitHub Auxiliary-only --bundle to
  source-verified Diffusers model_index nested shard sets, ASR/TTS
  processors/codecs, NeMo archive streaming/extraction and
  release-specific recursive dependencies under one pin/manifest.
  Current --bundle is a user-selected subset and cannot claim a
  complete model/codec assembly, support auto-loading, or run without
  newly qualified source parser and license checks.

- [ ] Extend cloud profiles beyond the narrow qualified AWS FULL_OBJECT SHA256 object route: broader S3 partitions/compatible vendors/credentials/checksum algorithms, Azure latest/SAS/managed chains and per-object digest-map prefixes. Keep explicit version, caller-SHA and conditional FirstSeen contracts distinct; never infer immutable versions or trusted raw hashes from unqualified validators or multipart COMPOSITE checksums.
- [ ] Extend ModelScope only through separately qualified alias authority and redirect/CDN/mirror/credential profiles. Selected missing sizes now use exact pinned HEAD; no alias-to-commit authority was established from revision echoes, timestamps or file last-modified IDs. The current profile does not close broader parity or independently prove server revision/membership behavior.
- [ ] Measure and qualify native Xet fetch coalescing/chunk caching and any persistent native-prefix protocol. The current bounded per-intersection complete-signed-set reader has counted overfetch/refetch and no performance claim; native process interruption restarts a full transfer. Keep per-term/partial-xorb proof limits, fixed CAS scope and existing elapsed-time/HTTP-trailer boundaries explicit.
- [ ] Close remaining finite convenience/compatibility gaps: required sidecar/adapter/sparse-quant policy, bounded auxiliary/presets, mirror/endpoint/env precedence and gate/license diagnostics. Preserve explicit source authority/no silent numeric fallback and separate loader/runtime plans.

- [ ] Qualify any future v1 migration only after separate authorization and proven reader/process quiescence; current removal supports originally protected roots only.
- [ ] Extend cleanup only through separately qualified exact ownership/recovery protocols for dead retained staging/general orphans and any later eviction policy. Current exact-snapshot operation deliberately retains them and every stable lock inode.
- [ ] Any additional lazy/raw-path/mmap consumer must adopt managed descriptor/open ownership or remain externally quiescent during removal. Observed named cache charge is not a process-global final-close/physical-free-space attestation.
- [ ] Qualify additional filesystem pairs before extending the explicit allowlist. Different st_dev values alone do not prove independent backing objects for Btrfs subvolumes, overlay/FUSE or virtualized views; retain branch-specific root device/mount checks and complete inode/ancestry exclusion. No unsupported pair gains acceptance from generic mocks.
- [ ] Separately authorize any needed namespace-only hidden-bind/subvolume/overlay filesystem fixtures before mount operations. Real target-root/unselected inode aliases and hidden bind aliases in both directions remain NOT RUN; no host mounts, block devices, new privileges or live cache actions are implied. Current tests use already existing distinct filesystems only.
- [ ] Independently qualify any broader local layouts, renamed/unnamespaced roots, missing mount identities or new destination-root creation before exposing support. Keep explicit selection, retained descriptors, bounded topology work and existing cancellation/rollback limits; real import still needs user-selected source/repository/commit/files and copying authorization.
- [ ] Finish the finite provider/loader parity ledger beyond qualified HF/GitHub/HTTPS/OCI/GCS/versioned-S3/Azure/ModelScope and explicit local-HF import slices: remaining external-cache layouts/filesystems, additional model hubs, unversioned/broader S3/Azure/compatible profiles, native Xet and broader OCI profiles. Opaque serialization/plugin loaders remain separate runtime work.
- [ ] Continue explicit source/license authorization and trusted-digest versus first-seen provenance through additional providers/loaders; acquisition grants no license or loading support.
~~~~~

#### model-execution

[.agents/plans/model-execution/TODO.md](../plans/model-execution/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

### 19 Nov 2026 — P12-C paged B1 in-flight cancellation accepted

- [x] Original0.8B paged ordinary CUDA now has a real post-enqueue/pre-Ready
  cancellation boundary using the existing qualification launch witness. Known
  cancellation requests cancellation on the original event, waits for physical
  status readback, retires queue/event ownership without initializing candidate
  Writes or constructing Ready, preserves committed root/all42 exactly, holds
  Vector/staging/page resources until completion, returns pool occupancy exactly,
  permits a valid replay and shuts down cleanly. Physical marker reports396
  submitted handles and final RTX306037MiB.
- [x] Deliberately dropping the same submitted future exercises the unchanged
  fail-safe `ResidentSubmission::drop`: root binding remains unchanged, service
  fences, one event stays pending,396 submitted handles plus source completion
  owners are retained in process-lifetime quarantine, and hybrid pool backing is
  not reusable. No recovery is claimed.
- [x] Focused feature `cargo check` passes with required kache/jobs settings.
  Two strict-Clippy invocations were externally SIGKILLed without a lint result and
  remain incomplete. Likewise two initial physical executions were externally
  SIGKILLed before terminal semantics. The direct known-completion physical run and
  final heartbeat-assisted unknown-completion physical run both exit0; heartbeat is
  transport plumbing only, not a correctness requirement. No high-level paged
  selector/default, native B2/B4/B8 transport, prefix reuse or overlap is selected.

### 19 Nov 2026 — explicit high-level paged selector accepted

- [x] Added public `QwenCudaStatePolicy::{Contiguous,Paged}` plus
  `ModelLoadRequest::QwenCudaWithStatePolicy`. **Historical19 Nov behavior** kept
  `ModelLoadRequest::QwenCuda` hard-bound to Contiguous; this is superseded by the21 Nov
  generic smart-config layer, where the explicit state policy supplies a user value for
  one knob. The request maps to the already accepted low-level
  `CudaSourceStatePolicy` only at the Qwen CUDA registration seam.
- [x] Existing fail-closed paged policy validation remains authoritative before
  source IO for positive page/append extents and context bounds. The original
  B1-only restriction is now lifted because native rows4/8 use the same Hybrid
  owner; legacy QwenCuda still remains Contiguous. Unit coverage proves invalid
  explicit paged policy refuses and valid B1/native-row policy advances to
  source-identity validation.
- [x] Focused selector tests pass 2/2; strict `qwen35-cuda` Clippy and
  `qwen35-cuda-serving` composition check pass with required kache/jobs settings.
  No new numerical/state/ownership primitive or physical claim was introduced by
  the selector itself; native B2/B4/B8 transport and SDK acceptance are recorded
  immediately below.

### 19 Nov 2026 — native paged cohort transport implementation checkpoint

- [x] Native source cohorts now reuse the shared `OrdinaryCandidateState` for both
  Contiguous and Hybrid state. Per lane, Hybrid gathers committed paged KV into
  admitted staging, runs the unchanged native cohort body with `KvInPlace`, scatters
  appended rows under the same original submission, exposes only Vector/fresh-COW
  Writes to Ready, then converts to canonical paged Domains after physical
  completion. Existing cohort/root publication authority is unchanged.
- [x] Preserved the useful optimized Contiguous B8 private-KV primitive. It is used
  only for `StateBindingMode::Distinct`; paged `KvInPlace` takes the simple existing
  per-lane KV append path while all other compatible B8 work stays physically
  batched. No second paged cohort engine or model-specific page primitive was added.
- [x] Production qwen35-cuda check, focused selector/policy tests, strict CUDA
  clippy and qwen35-cuda-serving composition check pass. The single compact
  original0.8B Contiguous-vs-Paged B2/B4/B8 prefill+cached-decode cell is now
  terminal-green: exit0 in306.84s, token/max bits and all42 exact, clean shutdown.
  Two earlier external-SIGKILL attempts remain incomplete only.
- [x] Public SDK integration is terminal-green without a new fixture corpus:
  `fabric_sdk` loads Contiguous then explicit Paged/native_rows8, offers8 concurrent
  4-token page-boundary requests with2 output tokens, observes native cohort width8
  on both, returns identical token IDs and shuts down cleanly. Marker
  `P12_SOURCE_PAGED_SDK_PASS ... contiguous_cohorts={8} paged_cohorts={8}
  tokens=exact final_shutdown=true`; exit0 in340.78s.
- [x] Public HTTP integration is terminal-green under the explicit child-private-net
  wrapper accepted by harness `4688cba`: the same8 concurrent4-token/2-output
  workload observes native cohort width8 for both Contiguous/Paged, exact token IDs
  and clean shutdown. Marker `P12_SOURCE_PAGED_HTTP_PASS ...
  contiguous_cohorts={8} paged_cohorts={8} tokens=exact final_shutdown=true`;
  exit0 in358.07s. Strict `fabric_sdk` test-target Clippy passes. No fresh
  matched-vLLM result is claimed: no local vLLM executable/module is available and
  the retained C8 workload is not identical to this SDK/HTTP cell.
- [x] Full-gate composition exposed one generic feature-boundary bug rather than a
  model bug: `HybridStateInventoryPlan` compiles under production `cuda-native`, so
  `ResidentPlaneLayout` must be imported there too. The import cfg now includes
  `cuda-native`, while `BTreeMap`/`BufferLeaseId` remain CUBLAS-only. Targeted
  production `cuda-native` check passes. A warmed full `scripts/check.sh` rerun
  progressed beyond that boundary and was externally SIGKILLed during the later
  ordinary-Qwen feature compile with no diagnostic; it remains incomplete.
- [x] Matched-vLLM feedback was attempted without installing anything. The exact
  pinned `f57d77f5...` layer store remains ~25GiB, but Podman no longer has a
  registered image index for that ID in this connector; after a temporary user+
  mount namespace clears the mount limitation, inspect returns `image not known`.
  The managed HF0.8B tree is still exact, so source is not the blocker. No layer
  reconstruction/re-registration or benchmark claim was made.
- [x] Complete-domain resident prefix fork primitive accepted. A fresh destination
  session validates same source/service/capacity/full domains, clones immutable
  domain ownership and publishes through its own validated replacement root;
  source-call wrappers require the same resident model. Original0.8B paged page4
  physically passes prefix3 fork + append1 COW versus replay with exact full logits/
  all42, independent root/session, immutable cached snapshot and clean shutdown in
 179.13s.
- [x] Model-neutral bounded prefix lookup/eviction is implemented in the engine.
  `2df8cbb3` supersedes the numeric placeholders: `PrefixCompatibility<K>`
  compares the original typed prepared-state key plus explicit sharing scope.
  `PrefixCache<U,T,K>` stores immutable `Arc` payloads under
  entry/weight caps, performs allocation-free greatest-exact-prefix lookup, prefers
  newest ties, refreshes duplicates and evicts FIFO. It cannot publish/restore state;
  backend validation remains authoritative. Two focused tests, strict engine Clippy
  and production `qwen35-cuda` composition check pass.
- [x] Explicit scoped worker integration is complete. `PrefixSharingScope` is a
  nonzero Copy authorization ID carried in `RequestLease`; existing Request literals
  and `request_text` remain unchanged/no-sharing, while `request_text_scoped` is the
  opt-in public SDK route. Generic restore runs immediately after session open and
  must report the executor's exact frontier; cache insertion occurs only after a
  committed state-only prompt publication. Qwen allocates the cache only for paged
  state and retains at most `active` snapshots / `active*context` semantic-token
  weight. Original0.8B page4/max_append64 prompt65 physically proves65 warm model
  tokens,1 same-scope hit,65 different-scope miss, identical generated ID and clean
  shutdown in172.98s (`P12_SOURCE_PAGED_PREFIX_CACHE_PASS`). First physical run
  correctly exposed cache-held snapshot owners blocking source retirement; executor
  retirement now clears the cache before resident shutdown.
- [x] Trusted HTTP scope injection is complete. `ServerBuilder::prefix_sharing_scope`
  captures one optional validated scope; request JSON/headers cannot choose it.
  `TextService` scoped admission defaults to fail closed and Runtime/Router opt in.
  The server capture path groups auth/metrics/scope/limits in one small immutable
  config rather than expanding the hot-call argument surface.7/7 server tests and
  strict serving Clippy pass. Original0.8B page4/max_append64 HTTP prompt65
  physically proves65 warm,1 same-scope hit,65 different-server-scope miss, exact
  output ID and clean shutdown in171.97s.
- [x] Bounded live-prefix retention and explicit stale-scope cache invalidation are
  accepted. `PrefixCache::invalidate_scope` returns `PrefixCacheEviction` entry/
  weight totals; Executor/Registry/Router/Runtime expose trusted
  `invalidate_prefix_scope`. This is a retained-cache purge, not cancellation:
  authorization owners must first stop/drain stale-scope admission, then invalidate.
  A server stop or different scope alone does not purge old entries. Qwen now bounds cache
  count at `2*active` and semantic weight at `active*context`. Original0.8B active1
  page4/max_append64 physically proves FIFO count pressure (newer prefix64 hit,
  oldest miss), purge2 entries/128 weight + invalidated-scope miss, then independent512-token
  weight pressure where prompt321 retains prefix320 for a1-token hit but evicts
  prefix256 so prompt257 fully replays. Final purge2/448, second purge0 and source
  shutdown clean in179.12s. This is retained-cache pressure.
- [x] Externally imposed finite resident page-pool pressure is physically accepted on
  original0.8B. A qualification-only RAII owner checks out real pages from the same
  pool; production gets only read-only diagnostics. With page4/max_append64 and a
  cached prefix64,192 pages are occupied and5952 external pages fill the6144-page
  pool. The cached1-token tail is refused prelaunch as Capacity with unchanged root;
  vector/staging candidates unwind exactly. After dropping pressure the same tail
  matches the baseline full logits bit-for-bit, and every allocated page is idle
  before clean shutdown in168.51s (`P12_SOURCE_PAGED_PREFIX_PAGE_PRESSURE_PASS`). One
  earlier external SIGTERM attempt is incomplete only. Qwen diagnostics expose
  current cache occupancy/bounds and paged-pool occupancy/max/page bytes; no
  cumulative pressure counters were added. This does not claim host/device OOM
  behavior.
- [x] Fresh review of the recent prefix/paging/scoped-serving lineage found no new
  ownership, cancellation, scope-isolation, alias or feature-boundary regression.
  It confirmed physical overlap cannot yet be claimed: the physical queue is
  single-active and resident completion remains readback-coupled on one pinned CUDA
  logical stream. Added/qualified the first prerequisite only: same-service
  `OwnedCudaQueue::fork_stream` + non-clone `OwnedCudaEvent`. Physical L5 test records
  events on primary and fresh secondary streams before either wait over disjoint8MiB
  writes; secondary is still pending at first query and both final readbacks are
  exact (`P12_CUDA_SECONDARY_STREAM_EVENT_PASS`). No scheduler/StateRoot/queue-width
  change follows.
- [x] Event-backed resident lifetime is now physically accepted. `ResidentCudaInFlight`
  owns one armed `ResidentSubmission` + same-service `OwnedCudaEvent`; known completion
  waits the event then reuses the original readback/validator before Ready, cancellation
  retires after the event without initializing writes, and unresolved drop keeps the
  existing completion-unknown fence/quarantine path. A dedicated weak completion owner
  is retained through unresolved quarantine (`quarantine_owner_delta=1`). Physical
  marker: `P12_CUDA_RESIDENT_INFLIGHT_EVENT_PASS ... queue_width_unchanged=true`.
- [x] Generic bounded multi-flight support is now physically accepted without changing
  production concurrency policy. `PhysicalQueue` stores a bounded active-ID set;
  `queue_for` deliberately remains active_capacity1 until model adoption.
  `PhysicalServiceBudget` now multiplexes one already-charged provider envelope across
  overlapping known flights: first marks Submitted, last known completion marks Ready,
  and unknown completion still fences the envelope/card. No duplicate alias policy was
  introduced; `DeviceEventLedger::submit` remains authoritative. Host contracts:
  queue6/6, physical-service5/5. Real CUDA bounded2 dual resident flights on distinct
  streams/outputs retire in reverse order with exact8MiB readback and reusable service
  (`P12_CUDA_RESIDENT_DUAL_FLIGHT_PASS`).
- [x] Current public Qwen/source B8 performance was rechecked on the existing SDK path
  instead of creating another benchmark fixture:8 concurrent original0.8B requests,
 48 prompt +3 output, one warm wave then one measured wave. Exact native B8 stayed
  green. Steady contiguous4888.231ms/4.910 output tok/s with mean token commits
 4523.086/4705.276/4886.792ms; paged5080.588ms/4.724 tok/s with commits
 4567.294/4818.167/5075.042ms. TTFT/prefill (~4.5s) is overwhelmingly dominant;
  contiguous decode intervals are ~182ms/B8 cohort and paged ~251/257ms. Historical
  eager-vLLM B8 remains72.20 output tok/s on47-50+3 but is not a fresh matched run.
  Revalidation corrected the initial root-cause hypothesis: active8/context512 stays
  fully resident. Exact bytes: roots2=1,652,990,965; roots18=2,076,877,813; B8 cohort
  reserve=51,210,272; greedy=11,904; fit cap=4,780,616,032 under provider
  4,831,838,208, with `resident_weights=true`. The actual generic-source bottleneck is
  stateful prefill serialization: projections/stateless RMS are shared across B8, while
  remaining operators run lane-by-lane. Decode already has cached GDN cohort lowering
  and single-token B4/B8 attention. The stateless-prefill cohort lowering for QK-RMS,
  gate/sigmoid, multiply and SiLU is now retained because it is localized and composes
  cleanly with the existing packed-row arena. Latest exact warm48+3 B8 feedback versus
  the retained no-extension baseline:4888.231→4696.591ms contiguous (~3.9%) and
 5080.588→4907.715ms paged (~3.4%). Old `native_cohort`
  initial execution is fixed B4/47x4 and qualification-gated, so do not route production
  through it as a shortcut.
- [x] Shared multi-token prefill attention is now retained. The existing B4 CUDA
  attention primitive gained an equal-row `new_ragged_rows` ABI with private K/V per
  lane; rows=1 remains the decode wrapper. Ordinary B4/B8 prefill selects it only for
  equal-row groups of four (B8=two B4 launches), with the existing lane path as fallback.
  Real warm48+3 B8 stayed exact but did not materially improve TTFT versus the retained
  stateless baseline:4696.591→4701.433ms contiguous and4907.715→5022.809ms paged.
  Therefore attention is not the dominant remaining prefill cost.
- [x] Shared multi-token GDN prefill is now selected for equal-row B4/B8 ordinary CUDA
  cohorts. `TextPrefillCohort { rows, lanes }` keeps physical sequence geometry in the
  generic GDN runtime; controls/cache/recurrent scratch scale by sequence count; packed
  recurrent gather/scatter uses cache-slot stride; width-scoped GDN scratch lives with
  `OrdinaryCudaCohortValues`. Canonical Conv/Recurrent roots still cross only typed
  `StateTransport` edges. The runtime word-copy primitive alone gets a2^21-word bound;
  the existing global1,000,000-word greedy/reduction/readiness cap is unchanged.
  Exact warm48+3 B8 under the default unoptimized test profile: contiguous
 4701.433→1007.301ms, paged5022.809→1160.106ms; TTFT4341.373→616.681ms /
 4503.152→649.944ms. That profile is correctness/relative-debug feedback only. The
  same commit/test rebuilt non-LTO/opt1/codegen64 completed at183.932ms/130.483 output
  tok/s contiguous and242.488ms/98.974 paged, with mean commits133.297/158.866/183.617
  and153.943/198.058/241.371ms respectively. Exact tokens/native B8 are unchanged.
  Current contiguous short-wave serving already exceeds retained historical ZG76.77
  and eager-vLLM72.20 tok/s; do not spend decode work against debug timing. Use the
  matched optimized profile for future performance feedback.
- [x] Continuous active-slot refill/regroup is now exercised through the public SDK. A
  width8 model legally reducing to B4 exposed that `OrdinaryCudaCohortValues` retained
  only a B8 GDN ABI layout: B4 `PackedBa` was16384B but the compiled ABI expected32768B.
  Retain B4 and B8 `GdnRuntimeWorkspaceLayout` descriptors on width8 while allocating
  scratch only once at the maximum width; active GDN plans select the exact band layout,
  so no per-token allocation or model policy enters the primitive. Direct four-request
  width8/B4 serving passed with `{4}` on every token. A warmed4-short+4-survivor+4-queued
  refill run produced `{4,8}` on every survivor and queued row, proving
  B8→B4→refill/prefill→B8 regrouping. Opt1/codegen64/non-LTO goodput: contiguous
  380.379ms/178.769 output tok/s, paged498.212ms/136.488 tok/s for68 generated tokens.
  The temporary probe was removed.
- [x] The first optimized paged-gap slice removes avoidable host allocation/H2D from the
  shared paged transport rather than adding a model-specific kernel. KV gather and fresh
  COW/page materialization previously allocated host-zero vectors and uploaded complete
  staging/page extents before device copies. They now reuse the existing pinned runtime
  word-zero kernel, chunked at its admitted2^21-word bound; `zero_dispatches` and Hybrid
  scatter accounting now expose that physical work truthfully. Root/COW/Ready/publication
  semantics and default Contiguous policy are unchanged. On the same matched non-LTO/
  opt1/codegen648x48+3 public-SDK cell, exact native B8 passes at184.409ms/130.145 output
  tok/s contiguous and205.724ms/116.661 paged, versus the retained pre-change
 183.932ms/130.483 and242.488ms/98.974. Mean first-token commit is133.988ms contiguous
  versus133.531ms paged in this run, removing the prior paged TTFT penalty for this cell.
  Strict `zerogravity-gpu` CUDA Clippy passes. A focused low-level
  `physical_paged_kv_` attempt was externally SIGKILLed while compiling before any test
  payload; a later exact-source SDK confirmation was likewise externally SIGKILLed after
  compilation and test entry, with no Rust/CUDA diagnostic. Both left no process/VRAM
  residue and remain incomplete infrastructure evidence; the terminal-green measurement
  above predates only the dispatch-count accounting correction, not the compute/zero path.
  Fresh current vLLM remains unavailable (no executable/module; pinned Podman image still
  `image not known`), so no new vLLM claim is made.
- [x] The next paged-gap slice removes the dominant per-page gather launch amplification
  with one reusable source-neutral CUDA primitive. `RuntimePagedPairGather` uses the
  existing 32-pointer pinned-kernel ceiling as15 key/value page pairs plus two full
  destination planes; page count, active words and destination offset are runtime
  scalars, and longer prefixes chunk through the same ABI rather than compiling
  shape-specific kernels. Unused fixed ABI page parameters alias an already retained
  source page but are unreachable under the checked page-count scalar. Page-table/root/
  COW/access authority remains in the existing owner. With page_tokens4, the48-token
  workload has12 pages/plane and therefore replaces24 copy launches per KV domain with
  one paired gather launch; device-zero staging remains unchanged.
  The same matched opt1/codegen64/non-LTO8x48+3 SDK cell is terminal-green with exact
  native B8: contiguous176.800ms/135.746 output tok/s and paged182.505ms/131.504,
  commits[129.424,153.479,176.519]ms vs[129.212,155.426,181.469]ms. Paged is now only
  ~3.2% slower in matched wall time versus ~11.6% after device-zeroing and ~31.8% at the
  retained pre-optimization baseline. No new fixture was added.
- [x] The paired gather now also zero-fills the inactive destination tail in its final
  launch when the staging plane fits the existing runtime-word bound, removing the two
  separate staging-zero dispatches without changing the full-capacity contiguous ABI.
  Oversized planes retain the prior bounded device-zero fallback; empty paged prefixes
  explicitly keep that fallback so staging is never left uninitialized. The same matched
  opt1/codegen64/non-LTO8x48+3 public SDK cell is terminal-green with exact native B8 at
  contiguous177.467ms/135.236 output tok/s and paged180.520ms/132.949, commits
  [129.797,153.805,177.178]ms vs[128.897,154.402,179.491]ms. The remaining matched
  wall-time gap is ~1.7%. The first physical attempt was externally SIGKILLed during
  compilation before test entry; residue/kernel checks were clean and one cached retry
  passed. No new fixture was added.
- [x] Re-ran the real mixed-length public-SDK refill shape on unchanged `e72030c`
  source after the paged transport optimizations:4 one-token rows +4 eight-token
  survivors +4 queued eight-token rows,68 generated tokens total, matched
  opt1/codegen64/non-LTO. Terminal-green result: contiguous400.383ms/169.837 output
  tok/s, paged422.572ms/160.919 tok/s, about5.5% paged wall-time overhead. This updates
  the older178.769/136.488 refill snapshot without adding a retained fixture; the
  temporary probe was removed. A clean source-neutral candidate fused device scatter
  append-copy with inactive-tail zeroing to remove fresh-page zero launches. One attempt
  was externally SIGKILLed after test entry; residue/kernel checks were clean and one
  cached retry passed at395.849ms/171.783 contiguous and421.159ms/161.459 paged. The
  paged gain versus accepted source was only ~0.3%, so the extra kernel path failed the
  production-selection bar. Source remains `e72030c`; the actual copy+zero-tail CUDA
  launch is retained dormant in `cuda::performance_candidates` for other-model A/B. Fresh
  vLLM is still unavailable; next prefer that matched baseline, otherwise profile the
  longer-decode paged residual before adding direct page-table attention or overlap.

- [x] Preserve rejected performance implementations as dormant cross-model candidates
  rather than deleting reusable mechanics. The21 Nov sweep reconciled the historical
  "fully removed" entries: selectors/runners/timing harnesses stay removed, while
  reusable kernels now live behind zero-consumer candidate components. The inventory is
  allocation-free lane regrouping; copy+zero-tail;17 BF16 GEMM strategies: the original
  13 LaneBlocked/CTA64/CTA256/M32-K64/paired-unpack/M128/N16 plus row-major shared-input,
  paired-column, split4 and inner-major warp-share, paired-column, unroll8, and the22Nov
  recovery of LaneBlocked shared-row terms64, Rounded-K64 paired BF16 segment-boundary
  conversion, Ordered-K64 weight-only `.cg`, and Rounded-K64 weight-only `.cg`; a padded
  32x32 recurrent U32 transpose in both directions; and cached-GDN launch-bounds
  min8/16/24. Existing already-retained B4/B8 attention, packed private KV, rotary,
  grouped state transport and stateless primitives were intentionally not duplicated.
  The22Nov additions physically compile on SM86; the reconstructed paired-boundary variant
  is byte/status exact against accepted Rounded-K64 on a physical two-segment case.
  Negative A/B results remove selectors/consumers, not these reusable mechanics. Parameter/
  policy experiments (partial residency, pack ordering, page size, CTA width) do not require
  duplicate primitives when the underlying mechanism remains available; invalid ownership/
  ABI designs such as the >32-binding single-launch B8 KV form remain intentionally dead.
  No production selector references these candidates. The initial and final candidate
  CUDA translation units compile through NVRTC on RTX3060/SM86; no model-performance
  claim follows. For old A/B strategies whose literal working-tree source did not survive
  Git/unreachable-blob recovery, the component is explicitly a reconstruction over the
  accepted arithmetic source, not a source-identical historical blob.
- [x] Repair the stale GPU test/feature matrix exposed while retaining candidates:
  unconditional inventory types now have unconditional imports; test-only graph/support/
  quarantine observers follow their actual consumers; `TextPrefillCohort` is handled
  explicitly by legacy cached-GDN manifests; and GDN runtime test helpers use the current
  lane-aware signature. Default, `qualification` and CUDA-native `cargo check --tests`
  pass. The largest `cuda-native-qualification` test and library checks remain
  infrastructure-incomplete because repeated attempts were externally SIGKILLed before
  any Rust diagnostic.

### Next continuation — no live campaign

- [ ] Establish independent large-CUDA distribution/state accuracy (session task44)
  under its declared numerical contract. Three matching IDs/112 finite domains
  and CPU-logit NMSE0.124241/0.090048/0.043837 are diagnostic, not a post-hoc
  tolerance grant. Preserve exact small-model references and original failures.
  The existing large composition diagnostic now reuses the independently accepted
  source-call archive reader to measure full-vocabulary and all112 state-domain
  cross-profile error together; CUDA Conv3 is compared explicitly with the retained
  history tail of original Conv4, while recurrent/KV retain their logical mappings.
  Results remain `same_contract_reference=false`/`full_reference_acceptance=false`:
  no27B CUDA-contract oracle exists on l5, and the retained22,126,120,608B original
  archive needed for the physical rerun is no longer present on this host.
- [x] Extend small CUDA to genuine populated contexts. Qualification-only resident
  trajectories cover both0.8B and2B through exact1K/2K frontiers using the existing64-row
  chunk contract with finite terminal logits/all42 finite state/clean retirement. The
  current **public SDK path now physically passes4K,8K and16K for both models** using one
  retained parameterized qualifier: context-2 prompt tokens +2 generated tokens,
  GPU-rooted per-token observations, exact producer frontiers, exact replay on a distinct
  session and clean shutdown. In the16K slice, the first0.8B attempt was externally
  SIGKILLed during Rust compilation before test entry; residue/GPU/kernel checks were
  clean and one cached retry passed (~62s).2B16K passed directly (~76s), closing current
  public serving through16K. These SDK cells remain serving/continuation evidence only;
  the independent populated all42 archive is absent on L5, so do not upgrade them to
  same-contract numerical closure. **32K changed the admission conclusion rather than
  closing execution:** the retained qualifier now accepts32768.0.8B32K entered the test
  twice and was externally SIGKILLed after~20s each with clean residue. A temporary
  assertion that2B32K must refuse exposed a stale assumption: public `QwenCuda` load
  actually succeeds. Current admission has supported streamed-weight fallback since
  `d16f096` (8Nov), whereas the old8.98MiB-over calculation predates that policy.
  The false refusal assertion was removed. Current admission is now directly
  inspectable through a retained host-only API backed by the loader's exact fit helper:
  active1/native0/provider4608MiB gives0.8B32K Resident total=3,427,684,813B and2B32K
  Streamed total=1,925,110,221B (3,762,552,832B source weights streamed, resident=0).
  A direct2B32K qualifier stayed alive~230s before external SIGKILL. Two later current
  compile-only `cargo test --no-run` attempts were also externally SIGKILLed before
  test entry, while the containing dotlink cgroup showed no memory/CPU/pids limit or OOM
  event and GPU stayed idle. Two owner-requested direct trace runs now sharpen the
  boundary: the exact optimized0.8B32K retained public-SDK binary, run with Cargo removed,
  **passes once end-to-end in185.18s** with exact replay/independent sessions/exact
  producer frontiers/clean shutdown, then the next identical run receives explicit
  `SIGKILL from outside` at~80.7s. Record0.8B32K as current capability-passing but
  infrastructure-flaky; do not upgrade this to independent all42 numerical closure.
  Current retained2B32K reruns now close the infrastructure ambiguity: matched optimized
  execution remains alive normally and reproducibly reaches the existing600s
  first-response deadline, failing with the explicit populated-context timeout at
  ~616–617s total rather than SIGKILL. This is a performance/progress result, not
  numerical acceptance. Partial source residency, state-path-first pack placement and a
  bounded16MiB serial source page were tried against the same cell and did not materially
  move the deadline; the production experiments were removed. One real admission debt is
  now removed: ordinary CUDA attention no longer allocates its obsolete capacity-sized
  global scratch reservation because the selected tile-local kernel consumes none. At32K
  this removes138,428,516B, shrinking workspace151,012,757→12,584,241B and making the
  low-level two-root2B model fully resident at4,702,464,913B. Public source-call keeps
  the intentional four logical root slots, but the explicit paged-state policy now prices
  only physically reachable shared-prefix/COW state instead of four full contiguous KV
  slabs. Host admission keeps all2B32K weights resident. Physical public-SDK A/B at the
  same32K capacity/1024-token prompt is283.22s contiguous-streamed versus28.56s
  paged-resident (~9.9x faster), and the full32766-token paged run passes in224.80s
  execution/260.34s wall with exact replay/frontiers and clean shutdown. A generic
  model-start `smart_config` layer now makes this class of choice once at cold start, not in
  the hot path. Modes: Exclusive ignores user values for supported smart knobs; Enabled
  (default) lets per-knob user values override Auto; Disabled uses user values/static
  defaults only. Qwen now has two extensible smart override fields: `state_policy` and
  `native_rows`. Auto evaluates their qualified cross-product with one exact source-call
  preflight per candidate using a fresh ordinal0 VRAM observation, prioritizing resident
  weights > wider native cohort > Contiguous tie. Canonical `QwenCuda` uses Enabled. A
  default2B32K/1024 run logged Auto→Paged and passed in26.51s exact. The existing active8
  public SDK cell now leaves native width unspecified; Auto chose width8 for both the
  Auto→Contiguous and user→Paged4/64 halves, actual cohort publication stayed `{8}`, and
  matched opt1 measured135.979/133.004 tok/s with exact tokens/clean shutdown. Nonzero
  legacy `profile.native_rows` becomes a user override; explicit `Some(0)` forces
  sequential while leaving other knobs smart. Future page geometry, placement,
  kernel/capture policy, etc. should plug into this same generic precedence/report layer.
  Do not repin outputs or resurrect the old refusal rule.
- [ ] Localize ROCm2B C4 warmup and C16/32/64 warmup/timed divergence (task39),
  without repinning expected IDs or attributing an unlocalized failure to kernels.
- [~] Close ordinary27B HIP HTTP504 and populated1K/2K references/serving (task11).
  The historical504 still predates resident75GiB routing, but the20 Nov exact-current
  liveness rerun is now blocked before HIP allocation by the X2 runtime closure, not by
  ZeroGravity serving: both installed clr7.2.4 roots require an LLVM22 library needing
  GLIBC_2.44 while the locked dev shell is glibc2.42. Exact `HIP_PATH/ROCM_PATH` does
  not bridge that ABI mismatch. The temporary reference-free HTTP probe compiled under
  the accepted opt3/codegen16/non-LTO test profile and private child-net isolation was
  accepted, but runtime loading refused before GPU allocation. X2 stayed at the exact
 274,448,384B/0% baseline and was restored to `b599db3`; probe/bundle removed. Repair
  the X2 ROCm environment separately before another27B/ROCm2B run. Update24Nov:
  process-local compatible loader restores actual ROCm SDK execution for all three
  models; see CURRENT_HANDOFF and CURRENT_BASELINE. HTTP/populated context
  qualification and missing approved 66-call/1K/2K references remain separate.
  R10 audit is complete and mixed; R11 remains staged/unlaunched. Review its older
  binary/budget before any fresh successor. Both context captures remain interrupted;
  the waived12GiB host-available threshold is not a current blocker.
- [ ] Continue genuine shared inter-session batching beyond current B8 decode/chunked
  prefill cohorts. Aligned prompt chunks up to the model's admitted chunk size share
  projection GEMMs while retaining private roots; B8 decode reuses the qualified B4
  stateful kernels as two groups. Dynamic grouping remains open, but do **not**
  resurrect the rejected global-active/native-B16 experiment as the next step: a
  same-path0.8B B16 measurement was slightly worse than two B8 groups
  (78.389 vs79.380 tok/s), while2B B16 regressed catastrophically (~44.9s/~42.0s
  warm waves). `MAX_ACTIVE_PER_WORKER=8` and native4|8 therefore remain deliberate
  until a materially different architecture/measurement justifies revisiting them.
  Bounded queueing already handles larger offered populations without widening the
  resident/native ceiling: same non-LTO2B47+3 run stayed exact/native-width8 at
  offered8/16/32 with66.24/68.10/69.06 output tok/s respectively;16 and32 are
  simply two/four queued B8 groups, not hidden B16/B32 execution.
  **21 Nov mixed-prefill grouping candidate rejected.** Current source already admits
  reduction-compatible mixed prompt chunks (for example48/49) into one native B8 and
  shares projection/GDN work, but FlashAttention only batches consecutive equal-row B4
  groups. A temporary source-neutral experiment kept scheduler/fairness/publication
  order unchanged, stably clustered only the private physical lanes by prompt-row count,
  restored logical session/readback order before publication, and let the existing B4
  attention kernel consume every equal-row quartet with per-lane fallback for leftovers.
  It added no GPU allocation or kernel. The exact public-SDK interleaved
  [49,48,49,48,49,48,49,48] +3-output cell remained singleton-exact and native width8,
  but matched opt1/codegen64/non-LTO measured299.985ms on unchanged source versus
  324.231ms and313.585ms with the candidate (~8.1% and~4.5% slower). The Qwen-specific
  wiring/probe was removed, but the allocation-free lane regroup/equal-group primitive is
  retained in `performance_candidates::LaneRegroupPlan` for Qwen2B/27B, Gemma4 and other
  shapes. Dynamic grouping remains open; do not select this candidate for the measured
  .8B cell, but do not treat that loss as a global-model rejection. Move next to the admitted populated-context
  ladder on L5:4K first, then8K/longer-fit cells, reusing the existing64-row contract.
- [ ] Optimize measured CUDA2B/HIP hot paths and run controlled comparisons after
  relevant correctness. Existing short eager/direct-API rates are not general
  HTTP/context/graph performance or proof of vLLM superiority.

### Current real-model feedback — items2/3

- CUDA0.8B/2B: both48-call native schedules now match the unchanged accepted
  references exactly:11919360 vocabulary words/model, all42 state domains/call,
  genuine feedback/frontiers and two repeats. Every case and original invocation/
  group/EOF/device retirement inspected. `native-output-fix-{08,2b}-r1/`;
  frozen binary`ac3b55e3`. Diagnostic milestone, not serving/full-reference or
  matched-performance acceptance. Earlier2B pass and0.8B failure remain.
- Fixed shared output-projection arithmetic: the source uses two interleaved
  K slices below three-quarter64-row tile occupancy, ordered accumulation above.
  Actual47-row output projection matched;48-row projection had43 BF16 differences.
  Typed handle/lifetime/resource/image joins and associated SASS confirm the two
  accumulation chains; no name-only kernel substitution or token-value patches.
  `output-projection-lineage-r{1,2}/`, `output-projection-images-r1/` retain evidence.
  Current recorder's standalone launches still have unsupported-schema argument
  gaps (zero ENTRY bytes); no aggregate-ABI/model-wide lineage grant.
- Extra early-operator capture failed atstep20 when its unchanged GPU snapshot
  arena filled. Its GDN autotuning/state differs from the accepted reference;
  it was not adopted as a replacement. Only fully persisted/hash-checked actual
  projection operands were used diagnostically. `early-operators-08-r1/` and both
  failed/passing native projection scopes retained. First disassembly dependency
  failure and first build-feature error retained; no SDK acquisition.
- Old Nix NVRTC/header paths no longer exist. Fresh native runners use retained
  approved CUDA12.9 package headers/libraries plus installed host C++ runtime.
  Both pre-inference loader failures remain; no SDK download or source repin.
- Original27B latest validation audited: both66-call numerical/state trajectories,
  SDK completion/disconnect and10 lifecycle scopes verified. HTTP504 and original
  BrokenPipe remain. `ordinary-semantic-disposition-r10.json`; not an overall pass.
- Shared source cache now reuses authenticated integrity chunks for adjacent
  page windows within its unchanged budget.30 existing integration tests pass;
  CUDA/HIP release builds pass. No measured serving speedup yet.
- Fresh27B HTTP/SDK scope is staged (`ordinary-semantic-inputs-r11.json`), not
  launched: latest read-only x2 guard12130418688B <12884901888B required.
  Watch`960f23ca` timed out. Owner now waives the12GiB host-available threshold
  and permits swap for new scopes; original guard failures retained. No device change. CUDA regressions
  and the complete assembled gate pass. Signed fixes: CUDA`a57590e`, cache`b9d8355`.
- [x] CUDA C1 quick benchmark: same approved sources/47–50-token inputs,
  greedy3 outputs, BF16/context1024, eager vLLM;8 warmups +16 timed requests/model.
  Mean request latency:0.8B native65.22ms/vLLM90.64ms (1.39× faster);
  2B native114.29ms/vLLM84.34ms (1.36× slower). All outputs and original retirement
  verified in all four runs. No observers or new reference/fixture campaign.
  Load times separately: native6.39/11.96s, vLLM113.13/114.08s; boundaries differ
  (native includes source validation). Short direct-API comparison, not HTTP,
  compiled/CUDA-graph vLLM, long context, batching or general superiority.
  `qwen-cuda-regeneration-tDW0EJ1I/c1-benchmark-summary-r1.json` retains samples.
- [x] CUDA serving hot path now selects directly from packed BF16 logits, returns
  a12-byte greedy packet and reuses the committed device token for decode embedding;
  full-logit readback remains for diagnostics. Same current optimized0.8B feedback
  binary: compact65.944ms vs legacy67.614ms mean, identical IDs/output (~2.5% win).
  Current2B compact feedback111.865ms versus retained native114.29ms/vLLM84.34ms:
  readback helps but is not the principal2B gap. Installed CUDA13.4 NVRTC now emits
  exact-SM cubin under the finite compiler context, avoiding driver PTX-ISA refusal
  without SDK acquisition or driver change. Feedback only; no broader speed claim.
  Next measured optimization target remains2B execution; prior native decode averaged30.97ms/token.
- [x] Shared BF16 GEMV now specializes the common16-lane256/512-term reductions
  at compile time while preserving the exact FMA/segment/lane order. Two quick
  release-feedback samples (LTO disabled only to shorten iteration):0.8B59.494–
  62.306ms vs retained vLLM90.64ms;2B85.383–87.441ms vs retained vLLM84.34ms,
  with identical IDs/output. Existing physical GEMM arithmetic/guard/retirement
  coverage passes. The measured2B C1 gap is now only low-single-digit percent;
  do not add complexity merely to chase ~1–3ms. Controlled standard-release/
  batched comparisons stay separate.
- [x] First ordinary CUDA inter-session decode cohort batches stateless math and
  the vocabulary head across four independent roots while retaining existing
  singleton stateful GDN/KV/attention primitives and atomic publication. Public
  Runtime feedback produced identical `[248068,198,90700]` on every lane:0.8B
  C4 50.50 tok/s vs prior45.04/vLLM60.85;2B C4 41.23 vs prior26.26/vLLM60.55.
  These are quick non-LTO feedback rates, not final matched benchmarks. A B8
  extension was exact on0.8B but flat at50.74 tok/s and was not retained; an
  experimental batched-GDN path diverged after the first token and was removed.
- [x] Narrow cached-GDN convolution batching preserves private recurrent state:
  four decode lanes use distinct retained cache slots for Conv only, then return
  to the existing per-session recurrent path. Rebuilt public Runtime feedback is
  exact `[248068,198,90700]`;0.8B B4 58.08 tok/s,2B warmed B4 ~45.8 tok/s versus
  prior committed50.50/41.23 and vLLM60.85/60.55. Batch code is admitted/prepared
  only when `native_rows=4`; sequential CUDA loads keep the original cold path.
  Quick non-LTO feedback only; broader stateful attention/recurrent batching remains open.
- [x] Cached GDN Decode+Gated now batches the same four cache slots while recurrent
  StateRoot copies stay private. Retained Decode uses gridY batch (`[4,64,1]`),
  Gated uses dense64 head rows; no arithmetic replacement. Public Runtime remains
  exact `[248068,198,90700]`:0.8B B4 63.90 tok/s versus58.08/vLLM60.85;2B B4
  45.50 tok/s, effectively flat versus~45.8 and still below vLLM60.55. Quick
  non-LTO feedback; full-attention/KV remains the next per-session CUDA lane.
- [x] Aligned cached full-attention now shares one B4 physical launch while each
  lane retains its own candidate K/V buffers and publication root. `blockIdx.z`
  selects the private K/V owner; the existing online-softmax arithmetic is unchanged.
  Public Runtime is exact `[248068,198,90700]`:0.8B B4 peaked65.03 tok/s and2B
  46.30 tok/s versus prior63.90/45.50 and eager-vLLM60.85/60.55. The B4 entry is
  precompiled only for `native_rows=4`; sequential loads keep the original path.
  Remaining2B gap is predominantly dense projection/GEMM scaling, not attention launch count.
- [x] Ordinary BF16 projection GEMMs now certify finite BF16 at the existing
  rounded store and OR the same status flag, removing the separate post-GEMM scan.
  Legacy three-buffer GEMM entries remain unchanged for other callers. Public B4
  Runtime remains exact `[248068,198,90700]`:0.8B65.63 tok/s vs65.03 and2B47.17
  vs46.30; eager-vLLM C4 remains60.85/60.55. Quick non-LTO feedback only.
- [x] B4 lane-strided output projection now reuses each BF16 weight load across
  four independent rows while preserving the exact16-lane/512-term per-row FMA
  and lane-add order. Existing physical GEMM qualification passes every synthetic
  case, including N=4/K=1024 at aligned/+4B views with zero mismatches and clean
  retirement. Public Runtime stays exact `[248068,198,90700]`:0.8B67.59 tok/s
  vs65.63/vLLM60.85;2B49.89 vs47.17/vLLM60.55. Quick non-LTO feedback only;
  the remaining2B gap is in broader dense projection execution, not output readback.
- [x] Aligned B4 full-prompt CUDA prefill now shares only row-independent projection
  GEMMs across four private activation/state lanes; embedding, causal GDN/KV/attention,
  candidate roots and publication remain per-session. Admission owns a bounded ~23.5–
  23.8MiB B4 activation arena and sequential loads allocate none. Public Runtime
  returned the same `"<think>"` as sequential on0.8B/2B; quick non-LTO paired warm
  waves:0.8B144.8vs203.2ms and182.3vs330.9ms across two runs,2B186.2vs230.5ms.
  Four distinct equal-length prompts also matched sequential 16-token continuations.
  This initial checkpoint covered equal full prompts<=64; generalized chunking is below.
- [x] B8 extends the same aligned decode/full-prompt path without inventing B8 state
  math: stateless projections and the exact lane-strided output head widen to8 rows,
  while GDN and full-attention run as two qualified B4 subcohorts over distinct roots.
  Quick non-LTO eight-request47+3 feedback is exact `[248068,198,90700]`:0.8B
  76.77 tok/s vs native4 71.90/vLLM-C8 72.20;2B62.59 vs native4 58.22/vLLM-C8
  73.70. Eight equal-length one-token-different prompts matched native4 lane-for-lane
  through16-token continuations. Activation/admission supports only4|8; wider dynamic
  cohort ceilings remain open.
- [x] Chunked/ragged CUDA prefill keeps intermediate native chunks state-only and emits
  compact greedy readout only on each prompt's terminal tail. Scheduler bands are
  compatibility-aware (same frontier/chunk geometry), so unequal tails regroup/fall back
  without padding or root aliasing; shared wave admission uses each model's context rather
  than a hardcoded512-token frontier. Quick non-LTO153-token x8 A/B stayed exact:0.8B
  777.87ms native8 vs961.53ms sequential (~19.1% faster);2B808.91ms vs1204.58ms
  (~32.8% faster). Ragged140/140/155/155/170/170/185/185-token prompts matched
  sequential lane-for-lane. A separate public-serving0.8B641-token x8 check crossed the
  former512 frontier and stayed exact `[561,10993,12681]`/`" The execution fabric"`;
  observed native width8 and warm3072.58ms sequential vs2903.86ms native8 (~5.5%).
  No new numerical tolerance or permanent fixture.
- [x] Partial offered populations now regroup through a shared B2 subcohort instead
  of failing when an admitted B8/B4 wave leaves two aligned rows. B2 shares only
  stateless projection work; stateful GDN/KV/attention stay on the existing private
  singleton path, while B4/B8 retain their qualified stateful cohorts.2B47+3 quick
  feedback stayed exact `[248068,198,90700]`: Count2 45.27 tok/s vs prior singleton
  36.12, Count6 now completes at49.50 tok/s instead of the previous unsupported
  refusal, and Count7 (4+2+1) completes at51.01 tok/s. Router/cohort unit gates,
  CUDA-serving compile and strict Clippy pass. Native model admission remains4|8.
- [x] Ordered large-K prefill GEMMs now use a64-row MMA tile only when rows>64 and
  K>=2048; smaller-K and all rounded/interleaved/lane reductions keep their existing
  kernels. The K/MMA accumulation order is unchanged; only independent physical rows
  share a larger tile. Controlled same-HEAD/non-LTO B4 47+1 prefill A/B on `ccf441d`:
  0.8B138.10->136.25ms and2B147.42->141.21ms, with the same public output. Geometry,
  CUDA-serving compile and strict GPU Clippy pass. This is a shape capability, not a
  Qwen-model selector; keep further row/K tuning measurement-driven.
- [x] Ordered B8 decode GEMMs with K>=2048 now stage64 K terms per tile instead of32,
  preserving the exact MMA sequence while halving K-stage synchronization. C1/B4,
  smaller-K and non-ordered reductions keep the prior kernels. Controlled same-HEAD
  non-LTO2B B8 A/B on `67586eb` stayed lane-exact:47+3 rose68.31->69.11 tok/s;
  decode-heavier47+16 rose147.62->153.61 tok/s (~4.1%). This is a shared shape
  specialization, not a model selector; retain only while longer decode keeps the gain.
- [x] Rounded-segment B8 GEMMs with64-aligned segment boundaries now reuse the same
  K64 staging while preserving the original MMA order and BF16 rounding points.
  C1/B4, interleaved/ordered/lane reductions and non-64-aligned segments keep their
  previous entries. Existing physical GEMM qualification with an added N=8/K=1024
  selected case passes aligned/+4B views with zero mismatches and clean retirement.
  Same-HEAD non-LTO2B B8 feedback stayed exact:47+3 68.83->69.49 tok/s and47+16
  152.93->157.28 tok/s (~2.8% on the decode-heavier run). Shared shape specialization only.
- [x] Interleaved-pair B8 GEMMs now use the same K64 staging for64-aligned K while
  preserving the two original FP32 accumulation chains and32-term chain-switch points.
  Physical GEMM qualification passes the added N=8/K=64 case at aligned/+4B views
  with zero mismatches and clean retirement. Same-HEAD non-LTO2B47+16 stayed exact
  and improved155.36->158.08 tok/s (~1.75%). C1/B2/B4 and other reductions are unchanged.
- [x] Rejected consolidating the four B4 canonical<->native GDN state-copy launches
  into one grouped typed-transport launch in the ordinary CUDA hot path. The candidate
  stayed lane-exact for the accepted2B B8 47+16 continuation, but a same-HEAD non-LTO
  A/B regressed157.47->151.82 output tok/s (~3.6%). The production integration was
  removed rather than retaining slower complexity. Keep the existing checked per-row
  state transport and the already-qualified grouped transport primitives available for
  other model/layout consumers; do not retry this exact launch consolidation without a
  materially different transport/fusion architecture and measurement.
- [x] Retained a model-neutral row-strided BF16 two-segment copy+certificate primitive.
  Caller-owned geometry supplies independent source stride/offset/length for each segment;
  the primitive performs one allocation-free raw-bit copy into two dense row-major outputs
  and certifies exactly the copied BF16 words without owning model/session/root policy.
  Host admission requires even BF16 word boundaries, exact service/extents, bounded rows
  and nonaliasing writable ranges. Physical RTX3060 qualification passes B2/B4/B8 exact
  bytes and destination guards; the B4 case injects BF16 +inf and observes status bit2.
  The ordinary direct-B4 GDN Conv adapter now uses it only for post-kernel row splitting:
  eight per-row BF16 copies plus two certificate launches become one checked launch, while
  the already-qualified/rejected state-transport architecture and GDN arithmetic remain
  unchanged. This saves9 launches per B4 Conv group (18 per B8 GDN layer). Same-HEAD
  non-LTO public canonical47+16 stayed bit-exact. Normal-clock2B paired A/B measured
  156.83->158.15 tok/s (+0.84%); reversed order measured156.01->157.60 (+1.02%). A
  lower-clock pair was also positive151.52->156.06, and0.8B measured204.83->207.54
  (+1.32%). Keep the adapter while these repeatable cross-profile gains hold.
- [x] Retained a model-neutral packed-BF16 private-B4 KV transition primitive, but
  rejected selecting it in the current ordinary CUDA serving path. The primitive owns
  no model/root/publication policy: caller-supplied geometry defines base/chunk/context,
  KV slab and packed-value offset/stride; one launch copies the exact committed prefix,
  appends current BF16 rows, zeros the future candidate tail and reports nonfinite BF16
  through shared status. Guarded RTX3060 qualification passes base/chunk cells
  0+1/64,7+1/64,31+8/64,511+1/1024 and960+64/1024 bit-exactly; the7+1 case injects
  BF16 +inf and observes the expected status bit2 while preserving payload/guards.
  A temporary B4 adapter derived all geometry from authenticated `KvAppend` descriptors
  and composed B8 as two B4 groups, leaving B1/B2 unchanged. Same-HEAD non-LTO public
  2B B8 canonical47+16 stayed exact on all eight lanes, but steady throughput was
  158.00 tok/s baseline versus157.90 candidate (~0.07% slower). Production integration
  was removed; keep the qualified shared primitive for other model/layout consumers
  where fewer transition boundaries may provide a measured win.
- [x] Retained source-exact batched rotary core primitives for future heterogeneous
  inter-session grouping, but rejected selecting them in the current ordinary CUDA B8
  decode path. The shared kernels accept independent per-row positions (plus an
  equal-position specialization) and preserve the existing FP32-FMA/BF16-boundary
  arithmetic without owning model/root/scheduler policy. Physical RTX3060 qualification
  compares B4 positions `[0,7,511,1023]` and repeated `[37,37,37,37]` against four
  independent source-exact rows bit-for-bit; rotary core launches reduce12->3. A
  temporary full BF16 adapter also qualified exact at8 launches versus32 per-row
  launches. The first serving adapter used host position writes and badly regressed;
  the equal-position specialization removed that regression, but controlled public2B
  B8 canonical47+16 pairs were not robustly positive: one normal-clock pair measured
  156.999->158.878 tok/s (~+1.2%) while a lower-clock pair measured126.135->124.736
  (~-1.1%), with all continuations exact. Production allocation/selection was removed.
  Keep the qualified batch math for future ragged decode or another model/backend, and
  only re-enable a hot-path adapter with a clearly repeatable measured win. A follow-up
  shared `angles_batched_explicit` primitive now carries up to eight independent positions
  directly in the launch packet, avoiding both a device position buffer and an H2D position
  write while still owning no model/session/root policy. Physical RTX3060 qualification is
  bit-exact against both the existing position-buffer batch form and independent source-exact
  rows for B2 `[0,1023]`/repeated11, B4 `[0,7,511,1023]`/repeated37, and B8
  `[0,1,7,37,511,512,1023,2047]`/repeated73; the rotary core remains3 launches versus6/12/24
  per-row oracle launches. A temporary cohort-owned BF16 adapter for the new primitive was
  again rejected and fully removed: the current `0f0af04` 2B ragged baseline completed
  exactly at160.678 output tok/s, while enabling the adapter repeatedly exceeded the same
  execution window during model load (at both2B and0.8B) and therefore produced no controlled
  positive serving evidence; an earlier exploratory candidate was only151.559 tok/s and noisy.
  Retain the allocation-free scalar-position primitive, not the unproven production adapter.
- [x] Retained a model-neutral ragged private-B4 cached-attention primitive. The aligned
  constructor remains a convenience wrapper, while the physical kernel can bind four
  independent causal frontiers and four independent private K/V owners without owning
  session/root admission policy. Physical RTX3060 qualification at bases
  `[0,17,63,127]` matched four accepted B1 launches bit-for-bit with zero BF16 mismatches
  and zero status flags. Keep this primitive available for dynamic/ragged model schedulers;
  higher layers must still authenticate each base against its own committed private root.
- [x] Enabled genuine ragged native cached-decode cohorts through the shared ordinary-source
  execution path without weakening prefill alignment. CUDA source wave policy now permits
  unequal decode frontiers only; source-call admission authenticates each invocation base
  against that session's committed private root before reader/workspace admission. Ordinary
  CUDA carries explicit per-lane positions for rotary and private stateful fallback, passes
  per-lane bases to the retained ragged B4 attention primitive, and no longer abuses a
  contiguous-token `Step` to represent four independent GDN sessions. Public RTX3060 source
  acceptance compared every generated token against serial B1 on distinct prompt frontiers:
  0.8B B8 counts `[47..54]` published width8 with producer frontiers `[48..55]`; 2B B8
  reproduced the same exact result; 0.8B B4 counts `[47..50]` published frontiers `[48..51]`;
  and the B2 fallback counts `[47,48]` published `[48,49]`. All eight-token continuations
  matched B1 exactly and each run observed native publication sequence1 plus seven native
  publications total. This is correctness/admission qualification, not a standalone perf claim.
- [x] Rejected collapsing the two B4 cached full-attention launches in B8 decode into a
  new additive B8 attention kernel. The candidate preserved the accepted2B 47+16 output
  exactly, but controlled non-LTO feedback was only156.21->157.37 output tok/s (~0.74%)
  and overlapped normal clean-run variation (~157.5 observed separately). The extra
  kernel ABI/code was removed. Keep the accepted singleton/B4 attention primitives;
  revisit wider attention only with profiling evidence or a materially different fused
  design that removes more than one launch boundary.
- [x] Rejected widening the accepted ordered B8 K64 GEMM from a64-column/4-warp tile
  to a128-column/8-warp tile. The generic candidate passed physical RTX3060
  M=256/N=8/K=2048 qualification at aligned and+4-byte views with zero mismatches,
  intact guards and clean retirement, and preserved the accepted2B47+16 token sequence.
  Controlled same-HEAD non-LTO serving regressed158.25->154.81 output tok/s (~2.17%).
  The specialization and temporary qualifier/runner were removed. Keep the accepted M64
  K64 primitive; do not trade occupancy/scheduling headroom for a wider M tile without
  new profiling evidence.
- [x] Rejected widening the generic ordered K64 row tile from N8 to N16 for large-K
  projections. The candidate reused the exact ordered MMA sequence and only doubled
  independent row fragments/staging; physical RTX3060 M=256/N=16/K=2048 qualification
  passed aligned and +4-byte views with zero mismatches, intact guards and clean
  retirement. Direct synchronized M=8192/N=16/K=2048 timing was materially worse than
  two accepted N8 launches: 362.4us mean/363.1us median versus 300.1/296.9us (~20.7%
  slower by mean). The specialization and temporary qualification/timing harness were
  removed. Keep N8 as the reusable small-row ordered K64 primitive; a future N16 path
  should use a materially different kernel/occupancy strategy rather than wider staging.
- [x] Rejected cooperatively caching/widening the B8 lane-strided input slice in shared
  memory. The candidate preserved the accepted 16-lane/512-term FMA and lane-reduction
  order and kept the original direct-input B8 kernel as a separate primitive; only input
  transport changed. On the representative M=8192/N=8/K=2048 head-page geometry,
  synchronized RTX3060 timing regressed613.1us mean/665.7us median ->873.5/875.9us
  (~42.5% slower by mean). Shared staging/synchronization cost dominates the repeated
  cached BF16 input loads/widens here. The candidate and timing-only harness were removed;
  retain the accepted direct-input B8 lane-strided primitive.
- [x] Rejected a register-only paired-column B8 lane-strided mapping. Each 16-lane
  subgroup computed two independent output columns and reused each loaded BF16 input
  value across those columns without shared memory or synchronization; the exact
  16-lane/512-term segment, FMA and lane-add order was unchanged. Physical RTX3060
  M=8192/N=8/K=2048 A/B was bit-exact with zero status flags, but regressed on both
  alternating synchronized passes: 0.5825ms -> 0.6598ms mean (~13.3% slower), then
  0.5319ms -> 0.6917ms (~30.0% slower). The doubled independent accumulator pressure
  outweighs the saved input loads. Candidate kernel/qualification code was removed;
  keep the accepted one-column-per-subgroup B8 primitive.
- [x] Rejected replacing the accepted B8 lane-strided eight-row accumulator with two
  four-row CTA groups inside one launch. The shared candidate preserved the exact
  16-lane/512-term reduction and passed physical N=8/K=1024 aligned/+4-byte qualification
  with zero mismatches and clean retirement. Direct synchronized M=8192/N=8/K=2048
  timing was slower: candidate681.9us mean/679.8us median on the first pass and
  716.5/696.2us on the second, versus the accepted B8 kernel604.4/663.6us. The candidate,
  timing-only harness and temporary serving runner were removed; retain the current B8
  weight-sharing primitive and do not split its row accumulators without new evidence.
- [x] Added reusable model-neutral BF16 layout transport and explicit GEMM input-layout
  primitives, then selected them only for the matching ordinary-CUDA B8 decode head.
  `DenseRows`/`launch_row_major_to_inner_major` bit-preserve `[rows,inner] -> [inner,rows]`
  into caller-owned scratch with bounded geometry, non-aliasing and nonfinite status;
  `Bf16GemmInputLayout::{RowMajor,InnerMajor}` keeps layout independent of reduction math.
  The inner-major kernel is currently admitted only for the already-qualified B8
  `LaneStrided{lanes:16,terms:512}` reduction: one aligned16-byte load supplies the eight
  independent BF16 row values at each inner position while preserving every per-row FMA,
  512-term segment and final lane-add order. Physical RTX3060 qualification proves the
  packer exact (including nonfinite certification), proves inner-major output/status
  byte-identical to row-major, and the full existing GEMM matrix remains zero-mismatch with
  guards/retirement intact. Alternating synchronized M=8192/N=8/K=2048 timing measured
  row-major0.4476/0.4534ms versus inner-major0.1351/0.1352ms; the pack is0.0377ms. A
  31-page head proxy including one pack measured13.696->4.557ms (~3.0x faster). Controlled
  same-tree non-LTO public2B B8 canonical47+16 serving preserved exact IDs/text and improved
  853.507ms/149.969 tok/s ->728.439ms/175.718 tok/s (~14.7% lower latency, ~17.2% higher
  throughput). A noisier hot-clock repeat remained non-regressing but narrowed to
  824.670ms/155.214 versus811.779ms/157.678. Production selection is geometry-only, reuses
  the existing cohort activation arena (no request allocation), and leaves B2/B4/prefill
  on the existing row-major path so the primitives remain available to other models/graphs.
- [x] Extended that same model-neutral inner-major lane-strided GEMM contract to B4
  without changing its `LaneStrided { lanes:16, terms:512 }` arithmetic. The new B4
  entry reads four independent BF16 rows from one aligned8-byte `uint2` load per inner
  position, while preserving the existing four FP32 accumulation chains, 512-term
  segmentation, lane-add order and BF16 output/status semantics. The shared selector
  admits `InnerMajor` by reduction geometry at B4/B8 rather than model identity, and
  the existing generic row-major->inner-major transport supplies the packed input.
  Physical RTX3060 qualification now checks B4 and B8 against their row-major kernels
  bit-for-bit with zero status. Direct M=8192/K=2048 B4 timing including the pack was
  0.272618ms row-major versus0.124513ms pack+inner-major. The ordinary CUDA B4 decode
  head therefore selects the same shared layout path using its existing cohort scratch;
  B1/B2 and prefill remain unchanged. Same-tree non-LTO public2B B4 ragged47..50 +16
  output A/B preserved identical IDs/text on all lanes and measured103.434->113.370
  output tok/s (618.755->564.521ms); after restoring the candidate following baseline,
  a fresh reverse-side run measured115.015tok/s/556.447ms. Keep both the primitive and
  adapter while this repeatable gain holds; neither owns Qwen/session/root policy.
- [x] Extended the same inner-major `LaneStrided { lanes:16, terms:512 }` family to B2.
  The shared B2 kernel reads the two independent BF16 rows as one aligned4-byte word per
  inner position, shares each weight load, and preserves two independent FP32 chains,
  512-term segmentation, lane-add order and BF16/status behavior. Geometry selection now
  admits InnerMajor at B2/B4/B8 with natural4/8/16-byte alignment respectively; no model
  identity or scheduler policy enters the GEMM primitive. The permanent RTX3060 qualifier
  passes B2/B4/B8 bit-for-bit against row-major with zero status. The ordinary CUDA decode
  head selects the packer for genuine width2 leftovers as well, while B1 and prefill remain
  unchanged. Same-tree non-LTO public2B two-request47/48 +16-output A/B preserved identical
  IDs/text and measured60.264->66.784 output tok/s (530.998->479.158ms); after restoring
  candidate following baseline, the reverse-side run reached68.943tok/s/464.151ms. Retain
  the B2 primitive and adapter while this repeated ~10%+ gain holds.
- [x] Added a reusable ordinary-CUDA `SigmoidMultiply` primitive without coupling it to
  Qwen scheduling. It performs the existing sigmoid, writes the same BF16-rounded gate
  as an explicit output, widens that exact rounded value, then performs the existing
  multiply and writes the final BF16 output in one launch. Its public source-neutral
  primitive/plan contract retains both SSA outputs and only the already-valid exact
  Input<->Output alias. RTX3060 physical qualification against the original two-launch
  sequence passes rows1/2/8/17/64 with bit-exact gate bytes, bit-exact final bytes and
  identical status; row17 deliberately injects +inf and both paths report status2.
- [x] Rejected selecting that fused primitive for the current2B B8 cached-decode
  sigmoid->multiply pair. Exact canonical47+16 output IDs were preserved, but paired
  non-LTO public-runtime measurements reversed with execution order: baseline158.943 vs
  fused156.946 tok/s (-1.26%), then fused159.035 vs baseline157.030 (+1.28%). Averaging
  both orders is effectively identical (baseline157.9865, fused157.9905 tok/s). The
  cohort peephole/adapter and temporary runner were removed; keep the independently
  qualified primitive for other models/graphs. Singleton selection was never enabled,
  because it would collapse the existing cancellation cut between the two logical nodes.
- [x] Retained model-neutral ragged prefill cohort execution without broadening compiler
  or numerical authority. `CohortRowSpans` owns only checked packed-lane geometry;
  ordinary-text `RowExtent` separates mathematical active rows from a stable plan-bounded
  pointer ABI; `PrefillProjectionClasses` derives compatibility from the complete
  authenticated static plan's exact all-row GEMM reduction signature; and
  `RuntimeWordTransport` provides one source/ABI for runtime-strided checked word copy/zero.
  No primitive contains model-family row thresholds, session/root policy or scheduler
  authority. Qwen's adapter only requires the same committed base and asks the source model
  whether row counts are structurally compatible. Each lane advances its own private root
  by its actual prompt rows; state-only/terminal grouping remains the generic scheduler's
  `prefill_has_successor` contract. Bounded activation/GDN views use the already-admitted
  max-row workspace and runtime active-row scalars, so mathematical rows are never padded.
  Host regression coverage proves active47 and active64 reuse one physical ordinary-text
  pointer ABI and that all GDN prefill stages reuse one bounded compiled ABI. A direct
  RTX3060 physical qualifier proved runtime-strided copy/zero exact with untouched gaps and
  outer guards. Public0.8B physical parity covered terminal ragged rows48..55 and the harder
  nonzero-frontier case112..119: all eight sessions first committed the same64-token
  state-only prefix, then ragged48..55 tails at frontier64; B8 outputs matched independent
  B4/sequential references exactly (`[264,264,264]` each lane) with clean shutdown. Fair
  same-tree non-LTO2B public serving on prompts47..50/16 outputs improved B4
  48.688->108.883 tok/s (~2.24x), and prompts47..54 improved B8
  48.290->178.399 tok/s (~3.69x), with identical IDs/text. An eight-shape same-process
  singleton reference stress can exhaust the existing cumulative PTX budget; native B8
  itself does not. References were split rather than weakening that compiler bound.
- [x] Ragged prefill terminal-head collection now reuses a model-neutral indexed BF16
  row-gather primitive instead of launching one last-row copy per lane. The primitive owns
  only exact source/output geometry, caller-supplied row indices, BF16 nonfinite
  certification and inner-major storage; it has no Qwen/session/root/scheduler policy and
  independently accepts every even width 2..8. The ordinary cohort derives each selected
  row from `CohortRowSpans`, gathers all terminal hidden rows in one launch, and feeds the
  already-qualified B2/B4/B8 inner-major head GEMM directly. RTX3060 physical qualification
  passes widths2/4/6/8 with exact BF16 output bits and expected status. Public0.8B
  prompts47..54/16-output B8 matched the eight independent singleton references exactly
  (all lanes emitted sixteen token IDs 264). Controlled same-HEAD non-LTO serving improved
  0.8B 199.451->210.127 tok/s (~5.35%) and2B 168.949->177.566 tok/s (~5.10%), with
  identical IDs. A reconstructed post-baseline0.8B run reconfirmed208.038 tok/s and exact
  outputs before the temporary benchmark harness was removed.
- [x] Ordinary CUDA rotary now consumes the already-retained source-exact B2/B4/B8
  batched rotary primitives instead of replaying the scalar eight-launch sequence for
  every token row. The wrapper greedily decomposes each contiguous causal span into
  8/4/2/1 physical groups; `Step`, session/root admission and the <=64-token causal-call
  contract are unchanged, and the underlying `angles_batched_explicit` primitive remains
  independently useful for heterogeneous positions in other models/graphs. Scratch grows
  only to one reusable B8 working set and is reused sequentially across groups. The direct
  RTX3060 wrapper qualifier exercised a47-row 8+8+8+8+8+4+2+1 span and matched the old
  scalar path bit-for-bit for query, key and status while reducing rotary launches
  376->64. The retained core qualifier also passes heterogeneous/repeated B2/B4/B8
  positions exactly. Same-HEAD non-LTO public serving on ragged prompts47..54 with16
  outputs preserved every ID (sixteen `264`s on all eight lanes):0.8B measured
  202.112->239.989 tok/s (+18.7%) in the first A/B and197.228->215.264 (+9.1%) after
  reversing build order;2B measured175.777->191.677 tok/s (+9.0%). Retain the shared
  wrapper integration; no Qwen-specific mathematical primitive or scheduler policy was
  added.
- [x] Evaluated selecting the retained heterogeneous-position B2/B4/B8 rotary primitive
  for ordinary unequal-frontier decode cohorts. The source primitive itself remains
  retained/qualified (`265e970`) for other models/graphs, but the ordinary decode
  consumer was rejected: public0.8B prompts47..54/16-output B8 preserved identical IDs,
  yet same-HEAD non-LTO A/B was order-sensitive and effectively neutral
  (224.499->226.805 tok/s first order, then225.880->225.249 after reversing build order;
  ~+0.37% averaged). The temporary `enqueue_positions` wrapper selection and benchmark
  harness were removed rather than adding maintenance surface without a stable gain.
- [x] Small CUDA populated-context qualification now covers0.8B/2B at1K and2K.
  Each cell starts from the accepted47-token prefill, advances by genuine64-token
  state-only chunks to the exact context frontier, emits finite terminal vocabulary
  logits, reads all42 finite state domains, and shuts down cleanly. Initial greedy
  token remained248068 and terminal greedy token248046 in all four cells. The0.8B
  legacy directory used its already-retained source receipt;2B used the compiled
  inventory-authenticated source directory. Temporary feedback runner was not retained.
- [x] CUDA offered C1/4/8/16/32/64 sweep:0.8B native45.59/45.04/45.46/45.55/44.80/refused,
  vLLM36.94/60.85/72.20/87.79/91.22/95.56 output tok/s;2B native26.24/26.26/26.32/
  refused/refused/refused, vLLM34.88/60.55/73.70/87.17/90.55/88.01. All measured
  outputs and original retirement verified. Native singleton, independent live
  sessions; vLLM eager active8, higher offered populations queue.47–50 input/3output
  tokens, context1024; exploratory direct-API timing. Native throughput does not
  scale; capacity refusals preserve private prior/candidate roots and budgets.
  `qwen-cuda-regeneration-tDW0EJ1I/population-benchmark-summary-r1.json`.
- [x] x2 ROCm runtime acquired under owner approval; fixed12GiB available-host
  threshold waived, swap≤8GiB permitted in fresh scopes. Identity/ownership,
  native budgets/deadlines, driver and host privileges unchanged. Official RDNA
  image digest`19ad8dc5fb3012f2d5810995f73e8bf069302056d2b4aa6fdf2d2ae5fa9a68ab`
  supports gfx1151. Actual packages: Torch2.11.0+rocm7.14.1,
  vLLM0.23.1.dev1+g9ddef7117.d20260901.rocm714, Transformers5.16.1.
  Device-free LLM import failed (GPU-dependent platform detection); retained.
  Metadata probe and all three GPU model executions subsequently ran.
- [x] Native HIP SDK timing scope:0.8B/2B C1..64 and27B C1. All39 waves,
  expected IDs, distinct session roots and original per-model/unit retirement
  verified. Native27B timed requests243.61/239.08s; higher populations not run,
  not memory refusals. No native fused batching.
- [x] ROCm vLLM0.8B/27B offered C1..64: all outputs and original retirement
  verified.2B C1/C8 whole cells match; C4/16/32/64 remain failed comparisons.
- [ ] Resolve ROCm2B batch-dependent output mismatch. Retained
  `qwen-rocm-benchmark-3gteresx/vllm-2b-summary-r1.json` confirms C4 warmup
  wave0/request_index3 differs, despite0/8 timed mismatches. C16/C32/C64 have
  2/32,2/64,6/128 timed mismatches, plus1/1/3 warmup mismatches. Expected
  [95726,26516,220], actual[95726,98019,271]. Warmup failures count; earlier
  “C1/C4/C8 match” shorthand was incorrect. Original summaries/logs unchanged.
  Failed run/source bytes/shutdown/original retirement retained. Cause unlocalized;
  not established as a ROCm kernel bug. Do not repin expected IDs or count these
  cells as accepted matched speedups.

Historical24GiB-total native sweep; output tok/s including prefill, offered clients.
Resident27B75GiB results are separate under signed`d16f096` below:

| C | HIP0.8B | vLLM0.8B | HIP2B | vLLM2B | HIP27B | vLLM27B |
|---|---:|---:|---:|---:|---:|---:|
|1|12.51|57.81|6.85|34.14|0.01243|3.85|
|4|12.28|79.12|6.96|60.23†|not run|7.18|
|8|12.14|125.70|6.86|74.85|not run|9.25|
|16|12.02|140.86|6.83|86.51†|not run|10.74|
|32|12.07|150.25|6.77|92.56†|not run|11.72|
|64|12.01|154.04|6.77|95.35†|not run|12.07|

- † Warmup or timed output mismatch; whole cell is not an accepted matched comparison.
- Same canonical47 input/3 greedy outputs/model, context1024, one warmup and two
  timed waves/cell. Both active limits8; above8 queues. Native physical batch1;
  vLLM actual peak-active/batch width uninstrumented.
- Native raw-text SDK delivery vs vLLM token-ID direct API; native CPU-source
  arithmetic vs stock ROCm BF16 execution. Not bitwise equivalence/full qualification.
- Native27B default24GiB TOTAL (including4GiB context) streams weights; vLLM uses78%
  of96GiB and loads50.22GiB weights. Not resource-matched. Native small scopes
  overlap runtime acquisition; device-free probes overlap part of27B. Exploratory.
- Load timers native/vLLM seconds:0.8B19.54/183.41,2B26.78/187.11,
  27B111.79/209.05. Different boundaries, not matched process cold starts.
- Native summary: `qwen-cuda-regeneration-tDW0EJ1I/hip-native-benchmark-summary-r1.json`.
  Runtime/results/audits: XDG state `qwen-rocm-benchmark-3gteresx`,
  `vllm-{08,2b,27b}-summary-r1.json`. All GPU owners retired; no active campaign.
  Benchmark helpers release-built/executed; subsequent assembled CPU gates passed
  (`composition-final-gate-r2.log`, `budget-final-gate-r1.log`).
  Reader preallocation repair passed and landed in`4f1e827` with its assembled
  final gate and ownership/dependency review.

### Ordinary27B — retained qualification chronology

Source/geometry/storage/streaming and numerical/SDK/lifecycle work below landed
by`4f1e827`; resident-budget qualification is signed`d16f096`. Preserve historical
failures and scope limits, but use the current continuation queue above rather
than old “remaining” milestones to select work. HTTP/context closure is still open.

- [ ] Complete actual27B ordinary HIP/SDK/serve, not the finite two-position route.
  Authenticated `Qwen/Qwen3.8-27B` geometry now drives the same ordinary template:
  64layers,112domains, untied head,851text roles/18shards. Finite CUDA profiles
  remain closed; source geometry grants no execution or numerical acceptance.
- [ ] Qualify bounded weight streaming and source/physical final readers.
  Whole-source BF16 storage is priced before upload; use existing source-page
  transport when resident weights plus workspace/roots/native owners exceed the
  default24GiB total including4GiB context. Explicit residency uses the separately
  admitted75GiB total; host ledger remains16GiB. Original
  source extent is separate from resident allocation; no float kernels changed.
- [ ] Independently audit the original CPU capture before native comparison.
  Existing approved source/image,66 genuine calls/two repeats, full64layers,
  fresh47/48/49/50 and uniform/ragged512→514. Capture completed:66 calls,
  19848 records,22126120608 raw bytes; contemporaneous foreground/group/container/
  EOF retirement recorded before owner receipt. Independent audit now passes
  all6 cases/6533182464 float words/851 roles, full digests, natural feedback and
  repeats. Accepted manifest`f226ad21`; raw`d9690f46`. No HIP parity, serving or
  CUDA-oracle claim follows. Accepted archive staged on x2 with full stream hashes.
  NativeR4 observed child exited0:66calls/6533182464 exact words, full vocabulary,
  natural feedback, independent roots and source/native final readers independently
  audited in `native-observed-reviewed-r4.json`. The supervisor then failed its
  stale descriptor-proxy PID/executable guard, before x2 rebooted. Observer-free
  never started; original terminal/results are absent. Preserve this failed
  campaign and limited observed acceptance; no full-R4/serving acceptance.
  Observer-free-only continuation keeps frozenR3/references; no observed rerun.
  Fresh guard pins boot/PID/starttime/executable without changing device/KFD/busy
  or12GiB checks. R6 staged but superseded unexecuted after
  review: mainPID0 did not ensure descendant retirement; post-start errors could
  skip watcher attachment. Watch`566a9940` cancelled. R7 reviewed/fixed/staged;
  pure/output controls and four stubbed-OS failure injections pass: launch
  timeout, receipt failure, transient status and interrupted wait. Observation
  survives these errors; signals stop only the exact owned invocation; attempted/
  indeterminate scopes are not labelled unrun. R7 manifest`730bcdeb`; watch
  `e89ad3c8` succeeded. Fresh guards/pins/unit/path checks passed with13650759680B
  available. Observer-free R7 launched2026-11-05T12:41:41Z, invocation
  `a31ca21457a24796ad21fb1ad0e3798e`. Only `state-parity`, unchangedR3/reference.
  Original terminal2026-11-05T14:37:14Z proves nonce/invocation, absent owned
  cgroup/KFD[]/busy0 and no supervision errors. Independent
  `native-state-reviewed-r7.json` passes all66calls/3137737728 state-logit words,
  611450880 KV-tail words, independent roots/natural feedback/final owners.
  Job2666 completed; monitor2667 stopped after retrieval/audit. R4 supervisor
  failure and missing original terminal remain; no full-R4 acceptance. Do not
  rerun observed numerics, duplicate launch/restage R7 or revive R6.
- [ ] Run actual-source admission, full-vocabulary/state parity, observer-free
  execution, cancellation/replay/final-reader and ordinary serving checks; then
  the complete assembled gate. Host tests/strict feature checks pass15 tests,
  including retained finite-source boundaries and exact managed manifest.
  Two earlier host failures (stale helper argument/new frontier assertion) are
  retained and corrected; call-free frontier stays0, runtime calls own extents.
  Evidence: XDG state `qwen-ordinary-large-rHMls4mk`; implementation integrated
  by`4f1e827`, with HTTP/context exceptions preserved above.
- [ ] Finish additive BF16/F32 GDN source storage qualification. Canonical host
  and x2 hostR2 exposed the same exact-type refusal: all48 original large-source
  `A_log` and GDN norm tensors are BF16; small-source F32 remains required.
  Shared CPU-source GDN descriptors now accept both independently, retaining
  original dtype/bytes and exact widening through existing upload; CUDA's F32
  contract stays closed. Model-source validation still requires its pinned types.
  Shared descriptor/ordinary-plan/storage regressions and strict checks pass;
  R7 release diagnostics/SDK built, but actual-source final-reader test failed
  on the tokenizer's old single-source pin. R6's test-helper type error remains.
  Tokenizer JSON differs only by seven added-token entries (33 total; max21B):
  source-specific BPE/automata accounting now shares the same authenticated
  NFC/Split/ByteLevel machinery and global owner; original26-token pricing stays.
  R9 assembled validation passes:22 tokenizer plus8 owner-accounting tests per
  exact source, strict HIP/CUDA consumers, release diagnostics/SDK and actual27B
  canonical source/plan/tokenizer/final-reader test. Small-source pricing stays
  unchanged; R8's incorrect special-token test expectation remains as a failure.
  Canonical514/active2 plan streams53786705920B original weights; host14720655712B,
  physical device15439853568B including4GiB context; estimates, not reservations.
  Repaired binariesR2 frozen unqualified. x2 host-capacityR3 passes all28 cells:
  contexts512/1K/2K active1/2/4/8 admitted as estimates;4K–32K refused under the
  original host/device caps. Source recheck and exact-invocation idle retirement
  pass. Frozen binariesR1 remain unqualified and predate both repairs.
  x2 hostR1 failed before source IO on noclobber lock opening; R2 source refusal
  retired its exact invocation/cgroup with KFD empty; both were host-only.
  Independent1K/2K original capture was interrupted by SIGTERM, child137; owned
  foreground/group/container/EOF retirement is recorded. Partial archive remains
  unqualified:104calls/3888records/all104 digests were the target, not a result.
  Host-private successorR2 preserved byte-identical inputs and R1's missing
  original-name absence evidence; it also received SIGTERM/child137, after11/104
  logged calls. Cleanup recorded; both partial archives remain unqualified.
  No active capture or accepted populated-context reference. A successor requires
  fresh identity and reviewed supervision. Shared scopes preserve small-model
  1K–16K and add large1K/2K schedules. R10 passes19 host reader controls/strict
  checks and release assembly; frozenR3 production bytes equal accepted hostR2.
  Capacity/refusal and reader preparation do not qualify actual contexts.
  Sequential C1 HTTP JSON/SSE/disconnect/replay coverage is authored separately
  from concurrency; existing population scopes stay unchanged. R11 stopped on
  a test-only constant-assert lint; runtime guard corrected. R12 strict/release
  assembly passes (1 host test,8 physical scopes ignored); SDK-onlyR4 frozen.
  Only HTTP qualification support differs from frozenR3; production and native
  example bytes are unchanged. No new HTTP physical acceptance.
  R5 lifecycle/SDK/sequential-HTTP campaign and terminal retrieval/audit are
  prepared only:13 fresh scopes. Its original full-R4 gate cannot pass after
  interruption. Successor R8 consumes limited observedR4 + accepted observer-freeR7
  honestly; same nativeR3/SDK-onlyR4 and deadlines/limits. Exact-owned supervisor
  failure controls and attempted/indeterminate/unrun runner controls pass;
  manifest`e8a35f90`, never staged/launched. Review found inter-case descendant,
  signal-handler lock and unit-name signal races. R8 preserved; R9 preparation
  adds case-cgroup checks, lock-free flags and pidfd-bound cancellation. Eleven
  ownership/four supervision controls pass; independent review found no launch
  blocker. Fresh exact guard/pins/paths passed; R9 exclusively staged and launched
  once2026-11-05T16:20:39Z, invocation`26c8c471c5f44b63896052bae63d596e`,
  nonce`9753bbec952d432abcf9562a33ddf8c8`; manifest`05e6cd11`, supervisor2729,
  monitor2730. SDK-complete/disconnect and healthy/session-known/snapshot-known/
  pending-known/readback-known/snapshot-readback-known exited0 with pass markers.
  HTTP-sequential failed101/HTTP504 at `qwen_hip_http.rs:98`, unchanged180s deadline;
  303.74s is cell duration. Stable live snapshot binds exact invocation and the
  HTTP after-boundary runner-only cgroup/KFD[]/busy0. All13 scopes then completed;
  independent retrieval/audit verifies12 semantic scopes plus HTTP101/504,
  authentic original retirement and no supervision errors.52 ordered case events/
  26 runner-only boundaries checked; indeterminate/unrun empty. Disposition:
  `ordinary-semantic-disposition-r9.json`. Original auditor's clean-supervision
  predicate also required semantic process success; supplemental disposition
  separates successful retirement from HTTP failure without changing old bytes.
  Staging log's inherited uppercase R8 labels are stale; filenames/hashes are R9.
  Never manufacture R4 terminal evidence. Retained-service bytes include state/
  scratch; do not confuse them with weight residency.
  Main now implements shared strided projection output/grouped partial windows
  for the concrete HTTP failure. Float operations/reductions/BF16, page/full-K,
  owners/cancellation and budgets are unchanged; all direct/prepared callers
  updated. Eight host mapping/status/scratch/extent controls and strict HIP/CUDA/
  Vulkan consumers and corrected R14 release assembly pass. Preserve R13's
  test-only integer-inference failure. FrozenR5 executed in R10: all15 scopes
  attempted,14 exited0 and HTTP101/504 retained. Logs report66 observed plus66
  observer-free calls, zero mismatches; independent retrieval/audit remains open.
  Original terminal records retirement for invocation`6448edba84244c1b9eb339908a7a2618`,
  nonce`42cfc1bc2aa8407ba8b1ceb07143254c`, owned cgroup absent/KFD[]/busy0;
  output errors include `BrokenPipeError(32, 'Broken pipe')`. No clean-supervision,
  whole-campaign or numerical acceptance before independent disposition.
  R10 is finished, not live; never restage/relaunch or overwrite its artifacts.
  Grouping did not resolve HTTP504; localize measured latency without changing
  deadlines or budgets. Row grouping is not cross-session native batching.
  No measured speedup, populated-context acceptance, current full gate or signature.
  Owner requires shared, additive capabilities—not per-model forks.
- [ ] Complete independent CUDA references on l5; Main owns implementation and
  execution, no new or resumed subagents. Authenticate runtime/provider/source/kernel identities; fresh
  captures do not replace missing legacy executable authority.
  XDG run `qwen-cuda-regeneration-tDW0EJ1I`: exact RTX3060 UUID/SM86, driver595.91.07;
  original retained image passed a CUDA tensor probe. Runtime-addressable memory
  is6088359936B, distinct from physical6GiB; initial equality assertion failed and
  is retained. Upstream vLLM image then failed LLM import on CUDA13 torchcodec.
  Existing CPU-codec image`f57d77f5` (no installation/download) runs both0.8B/2B:
  two actual47-token greedy requests/model produce `[264,264,264]`; source hashes/
  identities before/after and original foreground/group/container/EOF inspected.
  Earlier controller mount exposed guest-writable CID/receipts; review limitation
  retained with supplemental current-name absence, never replacement receipts.
  New ownerR4 mounts only payload/cache, keeps control files host-private and
  independently checks the original container name after cleanup.
  Torch2.13/cu129, vLLM0.31, Transformers5.17, Triton3.7.1; eager/V2/FA2/Triton-GDN.
  Full-vocabulary R1 refused callable serialization; R2's FP32-only assertion
  rejected native BF16. Deferred async exception reporting masked that first
  error as uncleared pending state, not a proven hook bypass/forward overlap.
  R3 snapshots public `compute_logits` native returns and actual input buffers,
  defers CPU drain, returns the same object and exactly restores hooks/methods.
  No head dtype, arithmetic, async or serialization-security changes. Three
  CPU-only controls pass; both models'48calls/16requests independently audited:
  fresh47–50 uniform/alphabet, two repeats, genuine feedback, all248320 vocabulary
  words/call,11919360BF16 words/23838720rawB per model; exact repeats/source pins/
  foreground-group-container-EOF retirement. Raw08`36350f39`,2b`f0b70f7a`;
  `full-vocabulary-{08,2b}-reviewed-r3.json` are discovery-only acceptance.
  Both genuinely unobserved16-request runs independently match public outputs
  and termination, with exact source/options/retirement verified:
  `unobserved-{08,2b}-reviewed-r1.json`. No plain full-vocabulary/state-bit claim.
  Bounded async transport passes host and independent actual-CUDA native-bit/
  stride/mutation controls:40MiB GPU arena +24MiB minimal snapshots,128MiB pinned
  host; nonblocking producer, independent GPU/host retirement. Both expanded
  captures completed and retired; `expanded-{08,2b}-reviewed-r1.json` audit every
  archived byte (5925722312 /10564249800B), all24 original layer/deferred-add
  boundaries and4032 physical state snapshots/model. Captured valid prefixes
  preserve continuity/repeat bits; live views are disjoint. All320 original text
  parameters associate with actual loaded packing/casts, and parameters/buffers
  match before/after. This producer casts18 original F32 GDN norms/model to BF16;
  native source contracts unchanged. Full vocabulary equals R3, public output/
  termination equals unobserved runs. These expanded captures are not full-reference
  passes: they omit actual context slot mapping, owner-boundary mutable metadata
  and classification inputs; consumer successors below extend that coverage.
  Constructor buffers are not independently regenerated.
  KV layout is head×token×(K256|V256), not a leading K/V axis. Fresh Mamba backing
  is invalid history, not assumed zero. Producer/native CUDA use history3;
  CPU/HIP history4 is separate. Slab padding/plain-internal invariance remain
  unclaimed. At this expanded-capture stage CUPTI was inspected only; later
  standalone lineage diagnostics below do not grant model-wide ABI, native CUDA,
  matched performance or later roadmap acceptance. R1 review found incomplete
  chunk-storage attribution, metadata-reference provenance and lifecycle order,
  not capture corruption. R2 strengthens all three; both actual metadata archives
  and9 adversarial controls pass; both full R2 audits passed. Review then found
  inventory subview order was not linked to archive logical offsets. R3 fixes
  that link and rejects a coordinated descriptor/inventory swap: both metadata
  archives and10 adversaries pass. `expanded-{08,2b}-reviewed-r3.json` rehash both
  unchanged native/vocabulary archives, bind792/1334 chunks and explicitly reuse
  pinned R2 byte/layer/source checks. R1/R2 remain immutable; current scoped
  acceptance is R3, not exhaustive effective-state/reference/native closure.
  Read-only R3 review found no remaining concrete order hole; not reexecution.
  Actual-consumer observer captures KV/context mapping, conv/recurrent arguments,
  gather/mask/scatter and classification CPU/GPU inputs;12 real-Torch CPU controls
  pass. 08 consumerR2 completed48calls/37848records/6873374472B with original
  foreground/group/container/name/EOF retirement; vocabulary/public outputs match.
  Independent08 consumer auditR3 now passes all48 calls/8432 events, actual
  classification/counters/mappings, conv mutation and gather/mask/chunk/scatter
  bytes/order. Earlier audits wrongly treated padded GPU schedules as active CPU
  lists and prompt progress as total decode progress. Source-derived corrections
  check full padded allocations/roles, not weakened expectations;19 adversaries
  pass. `consumer-08-reviewed-r3.json`; failed auditors/logs remain immutable.
  2B consumerR2 failed at step28 after9 public requests; partial5987762129B and
  original cleanup retained. R3 removed duplicate chunk-return copying but failed
  at step1. Both original tracebacks identify host-ring admission, not GPU or
  record-budget exhaustion. Neither failure has a complete archive/contemporaneous
  GPU-after receipt; later idle observations never backfill those omissions.
  GPU retirement was already independent of disk work. Corrected transport splits
  GPU snapshot admission from coordinator-owned host admission/copy; host leases
  retire after raw consumption, record credits after bounded manifest writes.
  Drain acknowledges both GPU and exact host retirement. First failure is latched
  before diagnostics; uncertainty fences/quarantines before logging and survives
  query/close races. No producer waits, async/options/cap changes or extra temporaries.
  Fresh2B R4 completed48calls/38102records/11209912072B; all original foreground/
  group/container/name/EOF retirement independently verified, GPU before/after41MiB.
  Full audit verifies source bytes, all24 layers/4032 states/8432 consumer events,
  exact vocabulary/public outputs, masks/conv/scatter and all transport frontiers.
  `consumer-2b-reviewed-r4.json`;288 real scatter links plus7 adversaries pass.
  GPU transport peak11034368B, host90827008B; final used/padding/pending0, no
  failure/unknown/quarantine. Limits remain40MiB GPU+24MiB minimal/128MiB host.
  Transport controls:24 host scopes/20000 allocator operations/600records;
  actual CUDA9 native-bit/stride/mutation records and3 stalled-writer records.
  Latest `tensor-archive-r6.py` / `expanded-consumer-observation-r7.py` fixes a
  subsequent minimal-error publication race with deterministic interleaving and
  callback-fallback controls. Successful GPU/producer paths are byte-identical;
  reuse physical success evidence explicitly, no model recapture or physical
  uncertainty claim for that delta. Original clean R4 capture remains unchanged.
  `consumer-boundaries-reviewed-r5.json` binds both scoped audits and controls.
  Raw K/V candidateR8 and audit bodyR4 now observe actual entry arguments and
  compare logical page mutation through the existing transport. Both actual
  layouts/24 adversaries and original-once/same-return wrapper controls pass;
  no new model execution, backing-padding or complete effective-readset acceptance.
  Native callback recorder/offline typed lineage/checked ELF decoder assembled
  separately as qualification support. Runtime-compatible build replaces the
  failed host-libc probe; all failed bytes/logs stay. R3 repairs rejected nested
  calls incorrectly popping outer frames;15 native host scopes/400 concurrent
  calls/eight wire adversaries pass. No callback CUDA/GIL/file IO/capacity waits.
  Standalone RTX3060 R3 independently verifies13 primitive cases/launches, three
  public-edge-associated executable images,5544 callback records, original
  foreground/group/container/name/EOF retirement and no inter-case synchronization
  in its driver trace. Cubin-derived extents match eight successful parameter
  queries plus three terminal invalid-index responses;34 metadata/eight query
  adversaries pass. `cuda-parameter-lineage-reviewed-r4.json`. Original CUDA-info
  metadata has two explicitly checked link formats; retain R1's decoder refusal.
  Earlier R2 control staging waits and unload-fixture failure remain recorded.
  Independent constructor regeneration now passes for both source configs:
  `constructors-lineage-reviewed-r3.json`,268435488 fresh original CUDA bytes,
  all30 named buffers/model before/after (25 unique,5 aliases/phase), complete
  fresh archive/source/config and original retirement. Accepted consumer raw-byte
  audits explicitly reused; no observed tensor bytes supplied as constructor input.
  Its24 launches/10 images have typed lineage, but **zero captured arguments**:
  producer-version129 was unsupported. These24 ENTRY gaps are permanent for R3.
  Earlier constructor R1 missing-config-context and R2 enum-check failures stay;
  both precede kernels and lack contemporaneous GPU-after receipts.
  Native argument recorder `cuda-lineage-r6/`, approved-runtime buildR5, now
  supports witnessed123/128/129 metadata, live typed handles, declared host extents,
  packed extra/Ex attributes and explicit unmarked threads.32 native scopes,
  400 concurrent calls,14 actual schemas,166 malformed metadata cases and8 wire
  adversaries pass on CPU; source/binary pins and original retirement inspected.
  Binary`22a8dcaa2bc33f6e96a5bb141c4f60a0631b3ff96999a78d682f9730b8309f5f`.
  Initial native parser refusal remains. No GPU/model run of the new recorder,
  worker bootstrap/event attribution integration or actual GPU argument acceptance.
  Candidate `argument-wire-r1.py` still points to R5 readers; prepare/test an
  explicit successor, not an in-place rewrite of executed capture/audit inputs.
  Paused here by owner; no next campaign launched. Resume combined model-wide
  argument/image observation, effective-state read/write and recurrent-axis proof,
  then native CUDA/serving. Native CUDA history3 already exists; do not impose
  CPU/HIP history4. No aggregate-field/model-ABI/full-reference/native acceptance.
  No retained package found in the inspected readable local/remote scopes;
  five local container housekeeping paths denied.
  Exact2B cubin and original FLA/causal-conv/FlashAttention qualification remain
  unavailable. No CPU substitution or source repin; accepted new discovery is
  not full CUDA reference or legacy-authority acceptance.

### Next end-to-end milestone

- [ ] Extend populated contexts beyond accepted0.8B/2B HIP scopes to remaining
  CUDA/general27B routes; retain full-logit/state truth, cancellation and physical
  ownership at actual extents. The older32K refusal was a pre-streaming capacity result;
  current public2B32K load is admitted; execution is now localized to a reproducible
  >600s first-response performance boundary rather than an indeterminate external kill.
- [ ] Extend/qualify serving concurrency through C1..C64 and general27B/CUDA;
  preserve missing-source/kernel/runtime refusals. Offered C64/active≤8 singleton
  execution is only a baseline, not native-batch acceptance.
- [ ] Measure matched vLLM workloads as each implemented path passes its relevant
  correctness/capacity checks; do not wait for the whole roadmap or batching.
  Match workload/settings/concurrency, report losses and limits. Unqualified
  experiments stay exploratory; no superiority claim without matched measurements.

### Deferred until Fabric and model/context correctness are complete

- [ ] Owner requirement: independently configure queue depth, active admission,
  batch members and per-step token budget; enable genuine continuous batching,
  including all eligible admitted work when it fits. Remove the universal
  eight-session/singleton policy ceiling, not physical/source/kernel safeguards.
  Reuse shared cohorts, original flights/roots and the arbiter. Cross-session
  kernels/state mappings and partial cancellation must work before promotion;
  no metadata-only batching or silent relabeling of serial work. This is queued,
  not part of the current populated-context correctness implementation.

### Current physical checkpoint — 31 Oct

- [x] Exact `.8B` native/reference inputs recovered offline; fresh phase-1
  cached47→50 reference capture and all 1,008 source-window retirements pass
  after selecting the existing explicit 8 GiB reference host profile.
- [x] Signed `2983bb7` replaces ordinary cuBLAS dependency with owned execution;
  exact `.8B` cached47→50, physical lifecycle/capacity and source gates pass.
  The historical private-provider refusal remains intact.
  [Current numerical evidence](../numerics-and-context/TODO.md).
- [ ] Owner30Oct explicitly resumes Qwen ROCm (HIP) on `pvl-x2` independently
  of wider CUDA reference gaps; approved2B/9B/27B model downloads into canonical
  XDG cache are allowed if needed. No subagents, source substitutions, SDK
  downloads or device-privilege changes. Current27B finite source/natural reports
  pass exact full64/fullV/all112-state with supervised exit/retirement in signed
  `825ade8`. Ordinary production/serving and general27B contexts remain open;
  bounded small-model HIP results follow below.
- [ ] Implement ordinary HIP through shared operators/physical owners, not a
  backend flag on the CUDA plan. Declare actual numerical/storage contracts;
  generalize real model geometry beyond24 layers/42 domains for27B. Preserve
  source-priced admission, independent roots, flights and physical retirement.

### Ordinary HIP continuation — 31 Oct

- [ ] Generalize actual geometry/backend execution for27B. Finite27B still
  pins2 positions/112 domains; it is not the ordinary small-model source path.
The former0.8B/2B populated-context continuation is complete in`8ffb511` below;
its1K–16K native/SDK/HTTP acceptance is not reopened by the27B extension.
[Numerics](../numerics-and-context/TODO.md) retains independent evidence.

### Ordinary Qwen execution checkpoint — 27 Oct

- [x] `ad82feb`/`f7ff4f9` add one call-free source-template plan for authenticated
  Qwen3.5 `.8B` and `2B`, retaining the exact source owner/workspace through plan
  and invocation lifetimes. The shared 24-layer schedule has42 state domains,
  chunks<=64 and context<=32768; old captured resident/batch paths refuse it.
- [x] `fe228ab`/`52bfb51` add the complete parameterized GDN prefill/cached
  schedule with explicit transport/state operations and no public second launch
  authority. Configuration/source/ABI remain explicit; source/host checks do not
  establish whole-model numerics.
- [x] Independently complete the interrupted ordinary-primitive review. The
  source-derived primitive series is integrated as
  `ea66b3a`/`68393e5`/`6b4a2ec`/`441fa64`, with RMS overflow/status, scalar ABI,
  alias, theta/KV-layout and CUDA compile/reflection gaps closed. It remains
  unselected and has no backend or launch authority.
- [x] The ordinary non-GDN projection/attention lowerer is integrated through
  the existing physical owner with authenticated tensors, queue/flight,
  status/completion/quarantine and `StateRoot`; the 28-Oct ordinary checkpoint
  below supersedes this earlier open item. No generated packet table,
  prompt/call/node identity or qualification fallback authorizes execution.
- [ ] Qualify `.8B` then `2B` full model, cached continuation, faults, shutdown
  and exact resource fit before enabling an ordinary serving route. Long-context,
  CPU, HIP and Vulkan cells remain independent gates.

### Current owner direction — 26 Oct

- [~] Every existing/future registry target follows the shared
  [correctness policy](../numerics-and-context/CORRECTNESS_POLICY.md): declared
  per-op accuracy, pinned independent task/model quality, separate determinism
  and exact source/state/physical ownership. Registry metadata is no execution
  or model-access authorization; unsupported adapters remain unqualified.
- [ ] Implement/qualify missing full-model/context/backend cells, beginning
  .8B47–50 then genuine long context on CPU/CUDA/ROCm/Vulkan. ROOT coordinates
  exclusively GPT-6.1 Sol xhigh lanes. Older Pi/Astra assignments and performance
  sequence below are superseded. The later30Oct mission resumes independent ROCm
  and correctness-gated timing; older blanket deferrals below are historical.

Historical24Oct: CLI and shared model units are integrated; Pi implements/executes,
Sol coordinates/reviews/merges, Astra designs/reviews architecture and math.
Local source21 shared state-certificate preparation passes the complete1793 CPU
gate, combined strict, five readiness contracts and optimized release build.
Current physical23/full2Bmath and both .8B/2B API/HTTP pass ROOT review;
current .8B/2B C1/C4/C8 singlepass rate AND wall wins are accepted. These
finite scopes do not grant fullmatrix/generalparity. Source20 x2's complete
shared HIP unit passes below. Independent Qwen natural feedback and learned
Gemma PLE hit/transfer coverage remain open; next whole-unit design proceeds in
parallel with local .8B→2B benchmark work. All78 signed commits are complete.
Latest user direction resumes all tracks now: separate Pi Qwen27B/Gemma4/
Vulkan/HIP/queue lanes alongside external C16 correction. C32/C64 follow shared
queue acceptance; physical jobs and quiet timings retain coordinated ownership.

Latest owner merge direction: complete the current Qwen27B/Gemma4/HIP/Vulkan/
queue units to a tested, mergeable checkpoint, assemble and reconcile shared
source, then integrate into main and retire completed checkouts. Keep original
reference roots while current checks use them. Broken source or a draft
controller is not a merge checkpoint; preserve pending physical scopes honestly.


### H/G/V physical checkpoint — 25 Oct pass 3

- [~] Three passes executed on pvl-x2.
  Root causes of passes 1-2 fixed and verified on hardware
  (`06b89da` E0308, `c217c35` V parents, `e6ab074` census,
  `3941a3c` Gemma envelope). Pass 3: builds/admins/binds all PASS;
  h-known-qwen-reload + h-qwen-final-reader-unknown PASS (full
  semantic closures); three real failures preserved
  (h-gemma-feedback-unknown: session-state identity/policy/fence
  assert + `scope closes only between completed proposals`;
  g-resident: parity row-upload fixture contract vs legitimate PLE
  row dedup; v-resident: adapter validator requires a false-permit
  field the producer never emits — physical case itself passed);
  19 cases stopped as dependents. No product defect established
  (qualification-gated paths).

### Current shared source20 hardware checkpoint — 24 Oct

- [~] Qwen natural2-position independent original comparison and Gemma learned
  PLE row-hit/H2D/full-state scope, retaining existing quotas/owners. ROOT reviewed
  Astra's complete next-unit design; two isolated Pi implementation/controller
  preparation lanes active, no GPU/reference execution before review. Qwen old
  teacher capture requires independently verified original fullV/prior/source
  join; otherwise fresh natural reference. Gemma reuses its genuine natural
  matrix and adds an actual-hit full35/fullV comparison plus final-owner scopes.
  No new public
  serving, source21 x2 artifact, general-fit or speed grant from source20 fixture.
- [ ] Gemma PLE twofixture source draft and prepared controller need corrective
  review before merge/physical work. ROOT finds diagnosticD2H exactly1B gate
  instead of positive and regressed dataFD/bounds. Original valid source20
  math/lifetime results unchanged; new all-hit/final-reader scope unexecuted.


### Qwen27B and Gemma4 optimization audit — 24 Oct

- [ ] Close isolated source113 as one checked model unit, then actual x2 source/
  state/fault/lifetime qualification: Qwen full64/all112, Gemma resident20/all35/
  fullV/all15KV and observer-free natural feedback. Grouped isolated CPU/strict
  checks PASS:5strict configurations,907CPU library tests/2comparators,46explicitly
  ignored cases. Exact source113/P1/P2 and original400v4 base remain unchanged;
  contextual410 continuous/compiler reconciliation is reviewed and affected
  strict/166boundary/7compiler-owner checks pass with all jobs closed;21physical
  cases explicitly ignored. Later RMS3/source6 excluded. Gemma's finite actual
  Resident20 and Qwen full64/armed-producer fault results follow below; Qwen's
  final Pending/Snapshot reader fault coverage is now closed on frozen469 below.
  Keep current C8 assembly separate.
- [ ] Reconcile frozen models113/P1 hooks and Gemma final-feedback fix with current
  shared CUDA readiness source, preserve arithmetic/backend boundaries, perform
  affected assembled checks and final complete gate before model merge acceptance.
- [ ] Qwen27: qualify natural and temporal decode/prefill, residency/admitted
  prefetch, packed projections, eligible optimized GEMM/attention/recurrent GDN,
  hybrid prefix checkpoints and serving through shared engine primitives.
  Current native route requires streamed weights and finite teacherfrontiers0/1;
  shared64-lane CPU-order BF16 dot is not TensorCore/BLAS. Preserve source/cast/
  reduction profiles rather than inheriting small-model CUDA permits.
- [ ] Gemma E2B final-reader ownership: source466 review finds Session/Snapshot
  drop `loaded` before final committed feedback's independent12-byte Output
  lease. Native/modules/managed-source guard can retire before a true final
  feedback release refusal. Pending already has safe ordering. Isolated Sol
  fix+fixture unit authorized: place `loaded` after inner+feedback; Session/
  Snapshot × healthy/exact final Output-lease refusal, Weak-only diagnostics and
  original actual service/native/source/quarantine owners. Preserve frozen466,
  completed Qwen P1 and readiness sources. Frozen469 ten-path fix+fixture passes
  grouped6control/4probe/all-target strict checks; independent Sol review and ROOT
  complete source/control/cost/archive review pass. ROOT authorized one bounded
  fresh admin/offlinebuild/four-case unit. Admin33537/offline GPU-free build73520
  CLOSED0; first Session-known28952 FAILED_CLOSED at semantic verifier's exact
  `device_with_six_roots_bytes` formula after native child exited0. Actual groups/
  one-reap/fullEOF/source35FD/cache-parent closure healthy. ROOT and independent
  Sol identify verifier-only omission: greedy12336B+six256B alignment guards
  missing from both exact expected totals; production sums/caps are correct.
  Corrected local verifier6controls PASS; new saved Session-known revalidation
  PASS without GPU replay, original FAILED receipts unchanged. ROOT reviewed
  full225line local collector delta/17pins and authorized remaining3 serial
  native cases, exact-known-error-only/source35/cache/binary/originalowner
  closure required. All4actual scopes now close with corrected local acceptance;
  ROOT independently verifies every report/source/cache/original+reader owner.
  Known:184→0modules/sourcecloseOK/model0/context4GiBdevice+2GiBhost. Fault:
  actual12Bfinalreader refusal precedes native retirement,184modules/617handles
  retained/full20GiBfenced/sourceclose refused. Every full35/30planes/fullV/
  one natural commit; original failed remote collectors and SSH1 remain explicit.
  No Session replay/Rust rebuild/serving or performance grant. Existing source466
  cache reused with only actual publication/activity locks writable; no second
  10GB import. Current11+118path isolated combined8package/alltarget strict and
  189CPU PASS/33explicitphysicalignored; original source/owner/EOF closures pass,
  first controller-only compilerfile cap failure preserved. Current12 differs
  only by test-fixture rustfmt outside118. ROOT now adopted models118 plus the
  source-bound2B cachedB4 unit together:173selected/172effective/46new paths,
  fresh mtimes, original README/lock and all unrelated source preserved. Current13
  has1629full files/492selected; combined strict/20sharedCPU/5ABI-source controls/
  authentic2B CPU inventory/reopen pass. Original excluded-vendor Cargo refusals
  remain failed, not executed vendor-test evidence. Optimized13 CLOSED0 and all
  original19physical scopes/healthy2Btrajectory PASS; original2B same-prior30calls/
  8112sections/fullstate/fullV exact. New2B fault global-vs-flight count mismatch
  is diagnosed; fixture-only15 correction builds, preserving every graph/source/
  fence guard. Current assembled phase and final
  assembled gate still required. Prior.8B measured checkpoint remains source11/12.
  Combined assembly results.
  Four-case report.
  Independent source evidence.
- [ ] Gemma E2B/E4B: dependency-based shared-tail fast prefill, PLE row reuse,
  optimized packed projections and eligible attention, physical SWA reclamation.
  E2B15owners/20shared tail exists; E4B needs24/18 and a new functional route.
  Optional vLLM fast prefill is off by default, not a universal baseline feature.
- [ ] Add functional Gemma E4B and12B routes;12B uses Unified geometry/MM mapping,
  no PLE/shared tail. Extend source/profile contracts before learned qualification.
- [ ] Gemma26B-A4B: learned router/grouped experts/dense+expert composition, then
  admitted expert sharing/hotsets/EP. Gemma31B is dense; qualify its learned dense
  path separately. Reuse the existing single raw K projection for configured
  K=V layers, preserving distinct K/V transforms and state. Select the exact
  optimized-router tie/reduction/scale profile; full-softmax fallback is not an
  identical floating-point schedule. Geometry/analytic contracts alone do not
  implement either learned route.
- [ ] Both families: shared continuous serving/temporal work, paged KV/COW,
  full-domain compatible prefix intersection and graph/capture ownership after
  actual source qualification. Shared target verifier/all-prefix rollback before
  Qwen trained MTP or Gemma assistant/KV sharing/sparse draft vocabulary.
- [ ] Later explicit codec/distributed/MM/LoRA profiles: do not substitute lossy
  FP8/FP4/KV codecs for original BF16 or assume source/hardware eligibility.
  CUDA-only fusion and CDNA/gfx12 AITER are not unconditional gfx1151 gaps;
  current ROCm Triton speculative GDN needs actual eligibility checks. Generic
  MXFP4 registry falls back for dense Linear; DBO rejects relevant hybrid/MM routes.

### Current model/backend checkpoint — 23 Oct

- Owner clarification: Qwen27B/Gemma4 must reuse the established .8B/2B code
  wherever applicable. Lift common allocation/residency/transfer/native ownership,
  model operations and family behavior to their existing shared layers; compose
  those primitives in each model. Before merging, inspect callers and a concrete
  reuse map, remove parallel implementations, and justify remaining specialization
  by actual source layout, numerical contract or necessary optimized kernel path.
  Distinct arithmetic/backend eligibility must not be merged by superficial
  operator similarity. Sol HIGH implements; ROOT reviews/reconciles whole units.
  Actual audit found duplicated family orchestration in27B. Sol extracts one
  substantive HybridDecoder composition consumed by BOTH small-model and27B
  recorders, with shared role groups/bindings/state schema. Packed-vllm delayed
  residual versus separate Torch/BF16 arithmetic remain explicit adapters.
  Astra initial review
  accepts the design; settled source/caller reuse and actual checks remain open.
- Shared physical successor now integrated MAIN/ISO345v3. Required local release
  and both small models' original full source/state/fault/API matrices PASS;
  x2 native3/portable6/rawtransport12 plus corrected shared4 HIP/Vulkan healthy/
  unknown PASS in finite scopes. Healthy source retirement and unknown source
  retention were rerun after fixture-only Oracle lifetime correction; production
  ownership unchanged. Original interrupted-controller/missing local13 proof
  remains explicit; fresh13 replay passed. No new learned large-model/performance
  grant. Qwen27B reachable native+managed facade compiles with Gemma; complete
  single-source qualifier/strict validation in progress. Next Gemma residency
  and multiple-native-set work follows Astra architecture-only review and Sol
  HIGH implementation; final assembled gate remains pending.
- Gemma optimized residency unit active in isolated Sol HIGH assembly, following
  Astra architecture-only design:
  reuse shared authenticated matrices/row transport, cold-select repeated full
  projections and tied embedding/head, widen output-row launches without changing
  full-K arithmetic, normal observer=None before D2H construction, original
  private packet/Ready/state publication. Complete source-shaped cold host/device
  inventory precedes fixed profile selection. PLE selected-row transport remains
  explicit. Implementation/actual numerical/serving/performance acceptance open.
- Shared native/context+Qwen opt-in Conv4 integrated301selected paths. Both small
  Qwen models' required release full physical/state/fault/API scopes and explicit
  streamed2B faults PASS; full isolated gate14 LAST PASS1747Rust/0failed/allchecks.
  Original x2 native3+HIP/Vulkan transport12 also pass their finite scopes only.
  Conv4 transport is not learned27B numerical closure.
- Astra HIGH architecture/design only; Sol HIGH owns implementation. Gemma44v5
  now guarded/fresh-mtime integrated MAIN/ISO343selected paths. Unsafe lowlevel
  source-retention contract has one validated safe facade; source-neutral finite
  HIP policy, full seven-cell/state/lifetime qualifier and shared round probe
  use the original engine/source/flight/publication owners. All parents/donors/
  modes/rootREADME preserved. Original CPU128MiB profile unchanged.
  Actual frozen MAIN314+44 executable on x2 PASS:7source-tokenized prompt cases,
  55completed comparisons/52commits/150rows/all35block boundaries/full262144V/
  all15KV final+prior pairs,46,858,240derived compared words/zero mismatches;
  real private feedback/decoded output, independent sessions/pressure/cancel/
  Ready discard/refusal/restore/reset/source close PASS. Actual shared-round16
  signed-subnormal/tie/cancellation cases and186native modules pass. Fresh
  unknown process:1completed producer/0roots/full16GiB fenced/source-close
  refused; original owners retain until process retirement. Healthy model close
  retains contextdevice4GiB/host2GiB until process exit. Both original local+
  remote source35/group/one-reap/fullEOF closures pass; sampled shared memory is
  not an isolated peak/bound. Three fresh-process ELF hashes differ explicitly.
  Complete actual checkpoint.
  Single1MiB synchronous source transport is a correctness baseline; no serving/
  performance/general HIP permit. Binder316 and the new shared physical-owner
  split were not executed by that proof. Next assembled gate/affected physical
  checks follow the coherent successor; gate16 accepted preceding316 only.
- Qwen27B actual original MKL dispatch identified SSE EXHAynn. Sol's shared Rust
  explicit normal-domain128split-table/non-FMA profile matches the authenticated
  connected H48 cached producer, including both exp calls and all786432state
  words bitexact; legacy2/48decay +5539state negative control preserved. Five
  reviewed paths integrated MAIN/ISO302selected paths with fresh mtimes; CPU/Qwen
  strict and existing operator tests pass. No learned
  model/native/serving/performance grant from this fixture closure. Subsequent
  actual full64 replay3 now PASS: two independent sessions each one INITIAL
  token ID11 then one cached token ID353, all1040original records/240896000float words bitexact, all112
  state domains/fullV/ALL4Conv frames,12position words. Source/archive/owned
  closures, precancel/actualpressure/output-retention/finalhost0/unfenced pass.
  Generic profile/wholemodel/native/serving/performance flags remain false;
  natural feedback, wider contexts and GPU qualification still open. Four
  qualification-example corrections now integrated MAIN/ISO with fresh mtimes,
  preserving exact immutable replay evidence. Full assembled gate15 LAST PASS:
  1752Rust/0failed/89ignored/269suites/allscriptchecks,314sourcepaths/rootREADME
  unchanged.
  Prepared-recipe successor also passes both small models' full CUDA/state/
  fault/API scopes. Latest prepared-binding release1 quiet .8B C1+78.62%/
  C4+26.67%/C8−1.09% remains singlepass; final gate16 PASS1752Rust/0failed/
  89ignored/269suites/allchecks accepted316before Gemma integration.

### Parallel model work — contained integration, 22 Oct

- [ ] Continue Qwen27B/Gemma source/runtime integration independently; merge
  contained completed units promptly. Use pvl-x2 Radeon8060S/gfx1151 ROCm/HIP
  for their GPU qualification/benchmarks; preserve exact HF source identities,
  source-derived complete allocations and full logits/state/cancellation gates.
  Existing remote Ollama GGUF inputs are not approved-HF equivalents. Current
  Vulkan/CUDA parity work is a separate implementation/qualification obligation.
- [ ] Gemma follow-on: qualify tokenizer/ordinary learned route and broader
  prompt/cached geometry plus learned cancellation/state lifecycle through the
  same engine; selected diagnostic exactness alone grants no public route.
- [ ] Independent follow-on units continue while short-HF validation runs:
  Qwen authentic H48/128 GDN producer and full64/112-domain schedule, plus Gemma
  family source-bound CPU completion. Preserve actual source geometry and exact
  numerical limits; unavailable learned arithmetic must not use legacy fallback.
- [ ] Gemma trained Rust execution requires exact learned BF16 arithmetic and
  independent source/state comparison. Payload/tokenizer/original CPU oracle
  now exist; native/serving/performance acceptance remains separate.


### Source-specific optimization backlog — 21 Oct, deferred behind current order

Source details and limits: [independent comparison](../fabric-vnext/PRIOR_ART_AND_REVALIDATION.md).
These are future operators/strategies in the same engine, not payload approval
or model support. Qwen parity/short benchmark/long→dense27B→Gemma remains binding.

- [ ] Dense27B: bind full trained source/state through bounded row/layer windows;
  amortize immutable reads across compatible prompt/request rows, account
  activation spill and genuine upload readiness. MTP metadata/tensors alone
  do not qualify target or drafter runtime; expert hotsets do not sparsify it.
- [ ] Gemma4 variants: source-real PLE, normalization/logit caps, SWA/global
  attention, configured K=V/cross-layer sharing, head256/512 and26B-A4B routing.
  Check graph padding cannot route experts or advance roots. Matching trained
  assistants may share target KV/embedding only under actual architecture maps;
  first qualify target execution and complete branch/precision ownership.
- [ ] Later sparse Qwen: stable finite top-k/tie/block ordering, source-selected
  expert grouping, hyperconnections and deterministic learned PLE lookup lane;
  runtime n-gram proposals are a separate stage. Source-dependent sparse masks
  and reduction/cast profiles cannot be grafted onto ordinary dense attention.
- [ ] Later DeepSeek: exact CSA/HCA/MLA/indexer/compressor/mHC/YOCO/Engram and
  checkpoint-matched DSpark/Markov/confidence contracts; typed dependency/liveness
  proof may eliminate dead prompt work only after every future state read is
  covered. Truncated bounded replay and perturbed sampling are explicit changed
  profiles, not exact defaults. Existing payload acquisition hold persists.
- [ ] Later GLM: distinguish KDA from GDN, MLA/DSA index/open-tail state, mHC and
  own trained MTP/taps. CPU/GPU placement, cached-expert group order and FP16
  prefill must have declared arithmetic; geometry or source names do not prove
  interchangeability. Existing payload/device holds persist.

- [ ] **Independent trained BF16/FLA checkpoint gate:** original
  Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 acquired
  through the existing bounded Rust cache pipeline; independent31-file/
  18-shard full hashes and1199-tensor header/index checks passed.
  Whole-model27B execution remains unqualified; bounded trained operator
  qualifications below do not establish full logits or112 StateRoot domains.
  Genuine original layer0 GDN reference now validates initial chunk64 and true
  cached continuation for teachers11/353,48 value heads and original BF16
  parameters. Plain/observed complete outputs, convolution/recurrent state,
  raw source readsets, full before/after source hashes and original owned
  retirement match. The serializer's V2 stride failure remains preserved;
  V3 raw-bit transport passes12 real PyTorch layouts. This is an independent
  public target. An isolated native composition now passes the authentic H48
  cached slice:804960 input and798720 output words, including the complete
  recurrent state, match independently before/after callers drop. The distinct
  BF16-gamma gated RMS slice also passes61632 intermediate,12288 final and
  24576 retained input words. Source hashes, original ownership, cancellation,
  real pressure and final reservations0 pass; strict/release builds and237
  focused tests pass. These operator changes remain isolated from MAIN;
  initial chunk64, native exp, complete GDN,112-domain state and full inference
  remain unqualified. A separate genuine public reference passes32 pure
  operator cases over16 roles,881856 raw BF16 input/output words, including
  complete248320-row head and17408-column down projection. The isolated
  native wide-role replay now matches all881856 words exactly; real pressure,
  pre-cancel, retained head/source after caller drop and final reservations0
  pass. Strict/release builds and17 source/relocation fixtures pass. External
  probes for other roles do not establish trained producers or full-model
  parity; these changes also remain isolated from MAIN.
  Six actual bounded native-provider startup/lifetime cases pass with the
  provider unloaded. Physical provider allocation/math admission remains open.
  Original
  Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc is now acquired
  by the same bounded Rust pipeline; independent official Git/LFS full12-file
  hashes,632 headers/320 text shapes,596BF16+36F32 tensors pass. Its4.548GB
  shard remains above the default4GiB complete-source guard. Genuine pinned
  official CPU two-profile reference capture now passes archive and owned
  cleanup validation: tokens11/353, four full248320 logits,168 canonical
  domains and60 actual intermediates. Official BF16 loading has617 BF16
  parameters; restoring only36 original F32 tensors gives581 BF16+36 F32.
  The profiles differ in47/49 raw tensors per step despite identical argmax;
  neither establishes Rust2B HF numerical qualification. First capture's
  cleanup-name bug is preserved; the repaired fresh run proves actual nonce
  container absence and process reap. Original Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17 pinned
  Transformers5.17/Torch2.13 CPU captures passed archive validation:
  tokens11,353, full248320 logits/all42 domains, actual layer0 stages.
  Keep official473-BF16 loader and source437-BF16+36-F32 profiles distinct;
  first-token argmax321 vs198. Explicit new CPU64 diagnostic vs source-mixed
  reference remains UNQUALIFIED: embeddings/direct layer0 norms and both
  QKV projections exact; layer0 convolution state exact,41/42 domains still
  differ. Full248320 logits differ214245/214285 words, maxabs .22119140625/
  .1875. First token exposes conv/SiLU signedzero; second exposes GDN state.
  Complete pinned convolution, chunk64/cached recurrent, coefficients and
  gated RMS arithmetic, then original GPU/FLA/state/streaming gates before enabling
  trained HF execution or27B serving. User authorizes required runtime/model
  acquisition/testing; dated source-free slice restrictions below are history.
- [ ] **Next trained reference gate:** qualify exact original HF BF16
  rounding/FLA order and independent source-trained logits/StateRoot;
  then bind the original profile to the existing per-op
  MathematicalBackend/SessionAuthority, with full physical
  device/SSD resource admission. Earlier source-free slices establish no
  full27B logits,112-domain state, native provider admission or GPU support;
  current owner authorization covers the required acquisition and testing.

- [ ] **Following ME-P0 real trained integration:** fuse the
  accepted analytical original source operators into the ONE
  existing forward_token/MathematicalBackend and
  SessionAuthority execution schedule, qualify original HF BF16
  intermediate casts and FLA GDN accuracy, source-trained exact
  full logits and StateRoot, tokenizer, physical mutable-state
  memory accounting, cancellation and device completion. No
  SSD/physical inference claim follows from the diagnostic bridge.

- [ ] **ME-P0 next after diagnostics:** wire the analytically verified
  Qwen original operators into the ONE existing forward-plan and
  TaskDriver/SessionAuthority (no second token loop or state issuer),
  with exact source BF16 intermediate cast and original FLA GDN kernels,
  real trusted tokenizer and full 248320 logits/42-or-more StateRoot
  domains against the pinned checkpoint. Only then begin
  SSD-resident streaming and measured Qwen3.8-27B physical throughput.

- [ ] **ME-P0 next numerical stage:** source-exact original Qwen
  full attention, GDN/MLP, grouped Q/K→V replication, A_log/gate
  transformation and BF16 intermediate numerical schedule using the
  shared original TaskDriver/StateRoot. Qualify tiny independent
  analytic operator/state gates before real approved trained Qwen3.8
  27B original full-vocabulary reference. Measured original Qwen3.5
  2B CPU/GPU end-to-end performance also remains open.

- [ ] **ME-P0 next:** bind source-approved original Qwen3.8 27B
  tensor/index/config and tokenizer to the existing mathematical engine
  with authentic head/axis geometry, strict trained CPU full logits/
  StateRoot, then source-verifiable immutable SSD extents with stable
  leased memory and measured decode/prefill. First finish measured
  Qwen3.5 2B CPU/approved GPU end-to-end performance and
  cancellation/physical readiness. Preserve no model/SDK downloads
  and held device launch policies without explicit authorization.

- [ ] **ACTIVE NEXT: ME-P0 Qwen3.5 2B then Qwen3.8 27B.**
  Begin with original qualified Qwen3.5 .8B/2B CPU and resident GPU
  source/state oracles, inspect release source ownership and exact
  model-2B profiling on the permitted CPU/GPU devices. Keep tests
  bounded to existing 8K context now; 16K/32K extensions remain
  separate numerical gates. Qualify a stable single-model fast path,
  original tokenizer/math/KV/recurrent/StateRoot and actual device
  completion first. Then implement checked immutable source shard leases
  above the present 4GiB executable-source gate and Qwen3.8 27B
  complete trained CPU logits, including SSD streaming and quant-aware
  physical placement. Do not fetch weights or launch held Renoir/gfx90c
  hardware without the corresponding permission and source integrity.
- [ ] **NEXT after Qwen: ME-P1 Gemma4 E2B→26B-A4B→31B**, independently
  source-bind tensors/reference semantics, PLE/MoE/dense quantization
  and trained CPU→GPU correctness before measured throughput
  optimization. **ME-P2 Qwen3.8 Flash-Next** follows with separately
  verified learned n-gram embedding/4B MTP heads, QSA/GDN/MoE and
  explicit Q2/~3.5bpw/Q4 source quant choices (NOT guessed files),
  speculative n-gram as a distinct runtime optimization. Other OSS,
  ASR/TTS/image/video/decision execution and multi-model router remain
  on their own deferred source-real gates.
- [ ] Preserve direct one-model-per-process execution and one
  shared-instance-many-pipelines as **one Rust fabric**; the accepted
  YAML DAG/compiler and extension schemas add no inference backend.
  Latest21Oct owner request authorizes parallel recursive pipeline/profile
  design after independent engine research. It must not delay ME-P0/P1 or
  imply new trained context/media/router execution.

- [ ] Enforce new owner priority: Qwen3.5 .8B regression, Qwen3.5
  2B highest-perf trained CPU/GPU, Qwen3.8 27B with SSD
  streaming/owned shard tensors, Gemma4 E2B, 26B-A4B, dense 31B,
  then Qwen3.8 Flash-Next QSA/GDN/MoE/gated residual/MTP
  and 51B learned n-gram embeddings. Every additional DeepSeek,
  GLM/Muse/Mistral/Llama family has a typed NOT IMPLEMENTED
  source contract until distinct trained CPU and GPU gates pass.
  No subfamily is generalized from metadata-only source support.
- [ ] Treat single-model local GGUF execution and multi-model
  pipeline-qualified execution as two frontends of ONE TaskDriver/
  SourceIdentity/StateRoot fabric. A reusable model instance
  serves multiple routes without another model process or implicit
  source promotion; named replicas/adapters require separate
  physical memory admission.

- [ ] After the accepted source-acquisition v1 cutover, use the existing
  pinned HF index-first path to inspect explicit original Qwen3.8-27B and
  Gemma4 26B-A4B index/config/tokenizer/chat/processor identities
  (see [acquisition v1 handoff](../model-acquisition/README.md)).
  Select an authorized exact revision and admitted local host. Do not treat
  synthetic >51GB transfer-plan tests, public model pages or cached bytes
  as authorization, execution-ready source, or trained CPU parity.
  2026-10-18 tokenless live metadata-only HF source observation resolved
  Qwen3.8-27B to `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`
  (18 shards, 55,586,113,293 selected bytes) and Gemma4-26B-A4B-it
  to `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
  (2 shards, 51,644,338,194 selected bytes); Gemma4 E2B-it commit
  `3e22461f65e89153144f8adb70e3b8c2cc9845a7`
  (1 unsharded safetensors, 10,278,848,001 selected bytes).
  No trained weights downloaded, locally owned, header-audited or
  model-execution-qualified yet.

- [ ] Acquire/bind authorized original config/index/tokenizer/checkpoint identities and choose a capable admitted host. Large BF16 sources exceed current local RAM; current executable source limit stays 4 GiB.
- [ ] Qualify real large (>4GiB) original trained shard payload on an
  authorized capable host using the already verified owned-shard
  implementation from 93a5622; independently measure resident
  allocation/physical RAM pressure and immutable lease lifetime. Next,
  develop the separately admitted SSD streaming extent architecture.
  The bounded source-only synthetic tests do not establish real large
  learned weight loading.
- [ ] Qwen3.8 27B: original HF grouped-head ordering and Q/K replication 16→48, explicit converted-profile permutations, untied head and source-derived norm/RoPE geometry.
- [ ] Gemma E2B/26B: shared GELU/multiply/scale/soft-cap, proportional RoPE, value norm/sliding/shared KV, E2B PLE/doubled FFN and 26B K=V/MoE branches; choose and qualify the exact reference-framework numerical schedule.
- [ ] Qualify actual trained CPU operators/full vocabulary/state/nonzero replay, official tokenization/templates/reasoning/stop behavior, sessions, rollback/checkpoints and resource refusal.
- [ ] Add the same source-bound forward plans and full physical GPU qualification per eligible device, preserving all state/actual-completion/cancellation guarantees.
- [ ] Keep distinct future heavy/hybrid recipes (Qwen Flash-Next, GLM, MiMo and source-defined QSA/MLA/KDA/indexers/hyperconnections), and broaden dense/encoder/pooling/reranking/LoRA support only through independent model/codec/backend gates.
- [ ] Preserve CPU-first family priorities; already-authorized parallel basics do not authorize model/SDK downloads or unsupported whole-model claims.

- [ ] Bind explicit original HF versus converted Qwen source profiles. Conversion permutes grouped/tiled V projections/constants/convolution/output, uses -exp(A_log) and adds1 to non-GDN norms; GDN swish is SiLU while full-attention gating remains sigmoid.
- [ ] Choose and independently qualify Gemma26B reference-framework routing/top-k/reduction/scale placement before production execution. Five analytic test-local routing cases are not trained source parity.
~~~~~

#### multimodal

[.agents/plans/multimodal/TODO.md](../plans/multimodal/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

- [ ] Opt-in, source-granted context-filter outputs as bounded,
  immutable, typed hints to ASR, acoustic-first diarization,
  transcript-text and separately source-qualified speaker-preserving
  translation stages. Default only prior committed session user/assistant
  records; opt-in tool call/result, app system/developer prompts and
  explicitly authorized shared data permitted. Generic include/exclude
  and typed decision-model choices operate after source ownership checks.
  Unsupported original ASR prompt dialect refuses or uses a separately
  verified correction stage. Actual audio A/B WER/CER/DER/translation
  adequacy, timestamp/partial-output correctness, consent/authorization
  and canceled-turn isolation are required before any runtime claim.

- [ ] Model each ASR (Qwen ASR/Whisper/Canary/Parakeet),
  diarization (separately sourced speaker recognition), LM, Qwen TTS,
  Qwen Image2.1 and future video as registered typed components,
  not separate per-node subprocesses. The ASR→speaker-tagged
  transcript→LLM→TTS single coherent pipeline must include rational
  clocks, codec validity, VAD, per-turn epochs, barge-in,
  bounded fanout/backpressure and correct playback ACK frontiers.
  Current TOML/audio/image graph skeleton has NO real media runtime.
- [ ] Enable native progressive image output only at complete
  source-valid VAE/tile/frame boundaries; partial latents or
  unverified solver steps are never playable. Actual media clocks,
  atomic commit barriers, ROS/transport and tested streaming
  quality/latency require source-real gates.

- [ ] Add typed sample/frame/codebook/latent/decision values, rational clocks, checked conversions and complete source-bound component/codec/processor assemblies.
- [ ] Prove a small real non-token encoder/decision task and bounded iterative task through the existing engine before broad media claims.
- [ ] Qualify CPU-first original ASR and non-AR TTS (Whisper/Parakeet and Kokoro candidates); then actual backend execution and measured streaming/audio quality.
- [ ] Add depth-AR/RVQ speech, dual-AR codebook TTS and genuine codec-based duplex neural audio (including Qwen-Omni) where source/license/resources permit; mock codecs or text cascades do not establish native support.
- [ ] Qualify seeded source-exact image flow/editing conditioner+VAE pipelines, then video temporal/3D-VAE/expert switching and synchronized AV commit groups; candidate families remain separately gated.
- [ ] Keep ternary PTQ/Hadamard codecs, schema/calibration decision heads and specialist encoders as independent codec/model/task gates, not aliases of Qwen.
- [ ] Implement RealtimeSession lanes/epochs, bounded media buffers, VAD/barge-in, presentation/ack/playback frontiers and transactional rollback without speculative/partial media leakage.
- [ ] Add per-model transport capabilities and authorized hosted TaskService adapters with privacy/cost/idempotency/Unknown reconciliation; no duplicate local runtime or guessed realtime guarantees.
- [ ] Complete MM-01..24 plus model-specific ASR/TTS/image/video/decision quality/clock/resource suites; no real media-model support follows from source-free mocks.
~~~~~

#### numerics-and-context

[.agents/plans/numerics-and-context/TODO.md](../plans/numerics-and-context/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

### Ordinary HIP multi-row implementation — 31 Oct

Reuse signed `55536ce` original references and CPU chunk arithmetic above; no
new native/model eligibility follows.

- [ ] Implement genuine source-profile multi-row math and call-free lowering.
  Current GDN phases are `InitialOne`/`CachedOne`; attention/source records cap64.
  Pinned original multi-row GDN uses `torch.linalg.solve_triangular` on padded64
  systems, not the initial-one simplification. Preserve exact contracts and
  separate CPU-source BF16 residual/eager-attention semantics from CUDA math.
  Keep all prior accepted arithmetic/lifetime evidence; production stays disabled.

### Remaining CUDA/ROCm qualification

- [ ] Owner30Oct expands completion to `pvl-l5` CUDA `.8B`/`2B` and `pvl-x2`
  ROCm `.8B`/`2B`/`27B`, genuine active contexts through supported fit, then
  C1/C4/C8/C16/C32/C64 serving correctness and matched vLLM optimization.
  Use x2 resources as needed; no routine permission prompts. The current27B
  finite unit is a prerequisite, not completion of ordinary/context/concurrency
  routes. Performance follows qualified cells; record every loss/unrun scope.

**Continue and finish.** Exact `.8B` cached47→50 and lifecycle/source gates have
landed. Broader reference scopes remain open; production stays disabled.

- [ ] Recover the exact additional2B reference `TextCutlassBf16Sm80` image
  (3,965,472 bytes; identity in `cuda/native/cubin_manifests.rs`). Approved2B
  model bytes are already in the canonical cache and load successfully. No match
  among1,252 SM80 images extracted from retained cuBLAS/cuBLASLt/Torch/VLLM
  libraries, nor their accessible embedded ELF inventory. The remote project
  cache also has no matching-size candidate. No substitution/repin.
- [ ] Obtain independently trusted active-context comparison inputs. The retained
  Rust reference is finite cached47→50 at512 capacity; the Python reference
  protocol is also finite, and requires retained original/capture-source,
  observer/collector and owner inputs not found in the current qualification
  root. Capacity-only48-token runs and analytic32K attention do not close this.
  Do not restore deleted runs or weaken the reference to manufacture acceptance.
- [ ] Finish ROCm on `pvl-x2`, explicitly authorized30Oct without waiting for
  missing CUDA references. Reuse cached approved sources; owner permits needed
  2B/9B/27B downloads through canonical XDG cache. No SDK/device-privilege changes.
  Preserve completed CUDA lifecycle/source gates and separate wider numerical scopes.


### Provider boundary investigation — 30 Oct

- [x] Trace the real refused call in a symbolized, isolated model-free process.
  Pinned cuBLAS runtime aborts initialization on any nonzero CUDART_INTERFACE
  query result; changing the refusal code cannot provide a fallback.
- [x] Test pinned `cublasLtCreate` under the same already-active original pool.
  It also returns status1 at the same private interface, before allocations or
  GEMM. Switching public BLAS APIs does not remove the dependency.
- [x] Inspect driver table metadata without initialization or callback execution.
  The runtime interface has13 slots; available public compatibility declarations
  leave several unspecified. No opaque callback was forwarded.
- [x] A temporary non-forwarding typed context-prefix probe advances only to
  mandatory TOOLS_RUNTIME_CALLBACK_HOOKS
  (`a094798c2e742e7493f20800200c0a66`). It still fails before allocation/math.
  Remove all temporary probes; allocator/provider source is byte-identical to
  `97c52ec`. These failed probes are not provider or numerical qualification.
- [x] Owner approved parameterized driver-only GEMM under the existing Rust
  engine/queue/arbiter, retaining pinned cuBLAS as reference. Model bytes,
  precision, exact cached47→50 acceptance and ownership limits stay unchanged.
  No partial runtime declarations, UUID allowlists or guessed callback ABIs.
- [ ] Broader CUDA active-context/2B numerical coverage remains open; the CUDA
  checkpoint's final gate passed. ROCm continuation is active as directed above.

### Current physical continuation — 29 Oct

- [x] Recover the exact `.8B` historical N1 bundle offline: 28 existing
  image/provider resources, 959,218,944 B. The two missing SM80 FlashAttention
  images come from the pinned retained reference image, not recompilation.
  All 11 approved model members match; structural preflight passes.
- [x] Correct phase 1 to use the existing explicit 8 GiB reference-fixture host
  profile. Fresh cached47→50 capture records full logits/all42/natural feedback
  and passes explicit retirement of all 1,008 source windows. Preserve the earlier
  4 GiB admission failure. Evidence-content SHA256 emitted by phase 1:
  `4cd19e05b31f8979a1fa6e73c0d73aa3b3f61d4392d62dc2467e57a92d7de82b`.
- [x] Failed cuBLAS creation retains its original pool and reports bounded
  resolver/allocation observations without masking the creation status if
  the diagnostic snapshot itself fails.
- [ ] Resolve ordinary cuBLAS ownership before model math. Fresh phase 2 fails
  `cublasCreate_v2` status 1 with one denied `cuGetExportTable` call, UUID
  `6bd5fb6c5bf4e74a8987d93912fd9df9`; allocation attempts/charges are zero and
  observation buffers do not overflow. A legacy `cuGraphInstantiate` lookup
  also refuses. The existing model-free dynamic-row identity test reproduces
  the same startup failure, before any GEMM. No opaque table passthrough or
  preloading around admission.
- [ ] Resume fresh ordinary comparison using the independently retained digest;
  then physical lifecycle/shutdown and admitted contexts. Production routing
  stays disabled. CUDA correctness precedes ROCm on `pvl-x2`; no subagents or
  benchmark campaign during this continuation.
- [x] Final CUDA-facade strict clippy, all 11 parity host tests and isolated
  `scripts/check.sh` pass for the contained harness/diagnostic changes. The full
  gate has 2,129 Rust executions/0 failures/83 ignored across 283 suites, plus
  its Python/shell/release/installer checks. Initial full gate exposed two
  umask-dependent cache fixtures; test-only repairs pass all four cache/diagnostic
  × umask0022/0077 combinations (82 executions). See
  [model acquisition](../model-acquisition/TODO.md). This source gate does not
  close the failed physical ordinary scope.

### Ordinary source-derived continuation — 27 Oct

- [x] Qualification-only `.8B` fresh prefill 47/48/49/50 physically passes on
  RTX 3060: all24 boundaries, all42 post-state domains, full248320 logits,
  consumed priors, natural greedy248068, four independent roots, retirement and
  conservation. Commits `eb38dd5`..`e99c76e`; this grants no ordinary route.
- [x] Shared call-free `.8B`/`2B` `ForwardPlan` and retained authenticated source
  seal landed as `ad82feb`/`f7ff4f9`; exact24-layer/42-domain schedule,
  contexts512..32768 and chunks<=64. Legacy capture consumers explicitly refuse
  the new template.
- [x] Complete call-free parameterized GDN transport/state schedule landed as
  `fe228ab`/`52bfb51`: non-null slots1..4, explicit initial/final/cache state,
  alias guards and crate-private flight-owned launch preparation. Host/source
  gates pass; current-source numerical/device launch qualification remains open.
- [x] Resume the interrupted `29b491d` review and integrate only inert ordinary
  primitives. RMS/head-RMS overflow status, SiluUp word order, `byte_size()` cfg,
  alias rules, dynamic KV rows, RoPE theta, CUDA/NVRTC source portability and the
  previously untested feature matrix are independently closed. The reviewed
  series is integrated as `ea66b3a`/`68393e5`/`6b4a2ec`/`441fa64`; no backend or
  launch authority was added.
- [x] Source-derived non-GDN projection/attention lowering is integrated under
  the existing physical queue/flight/completion/quarantine owner and sole
  `StateRoot` publisher; the 28-Oct ordinary checkpoint below supersedes this
  earlier open item. Production routing remains qualification-only.
- [ ] Requalify cached47→48→49→50, affected faults/cancellation/retirement and
  real-model shutdown on the assembled source; then `.8B` 512/1K/2K/4K/8K and
  16K/32K. Admit `2B` contexts only where the exact two-root resource plan fits.
- [ ] Run the final isolated `scripts/check.sh`, then the single serial matched
  campaign in
  `../serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md`. No 27 Oct
  performance cell has run.

### Reference capture and remaining runtime separation — 26 Oct

- [x] Four fresh packed47–50 original captures complete:408 same-request archives,
  31008 launches with complete argument fields, all24 layer boundaries/all42
  states/fullV/consumed priors/natural feedback and original owned cleanup.
  Earlier failed/incomplete parents remain failed. These are reference results.
- [x] Offline recipe emission from all three passing48–50 captures completes;
  81 added factories retain old packets/sites and exact source/ABI facts. Output
  remains qualification data; no production admission or native execution claim.
- [ ] Remove remaining shared rotary fault assertions/fixed-prompt qualifier
  dependency and case-driven model/GDN/native dispatch. Implement genuine
  parameterized kernels and explicit numerical configurations; do not move or
  rename test whitelists into runtime descriptors. Original CUDA scalar/source
  facts stay Rust fixtures. Parametric source proof/design is available only.

### Current owner order — 26 Oct

- [~] Sequential continuation after serving shutdown: fresh .8B prompt47/48/49/50
  originals, matching native profiles, real-model shutdown/faults, genuine long
  contexts/backend routes, then optimized matched C16 and27B. All23 approved
  model members freshly SHA-verified. New parameterized reference collector
  preserves original math/state/fullV/source validators and exact owner; source
  controls pass. Fresh47/48/49/50 original pairs now pass all24/all42, fullV,
  consumed priors and natural feedback;47 uses explicit separate postvalidation
  after its original controller report-size failure. Fresh complete packed
  v3 captures47–50 now pass; native comparisons remain pending. Native fresh48–50 remains
  unsupported until actual source/ABI/physical qualification.
- [x] Independently trace numerical-refusal retirement: D2H waits on the actual
  original stream; trusted comparison rejection precedes Ready and deliberately
  retains/fences the flight. No independent cleanup defect found; preserve the
  strict cross-batch failure and quarantine. Matching original/native profiles
  remain separate from optional batch invariance; no release or tolerance waiver.
- [~] Apply [all-model correctness policy](CORRECTNESS_POLICY.md), based on
  pinned vLLM/llama.cpp. Sol6.1 xhigh owns every lane; this supersedes older
  Pi/Astra assignments and performance-first continuations below.
- [ ] .8B initial47/48/49/50 and cached47→50: actual independent original and
  native outputs/state/physical closure. Original case5 strict FAIL101 remains;
  original N1/B4 QKVZ itself differs by six BF16 words at identical frontier47
  operands. The historical fifteen-transition archive lacks paired N1 frontier50;
  fresh47–50 original trajectories are now independently available. This explains
  the diagnostic, not native model acceptance.
- [ ] Genuine .8B512/1024/2048/4096/8192, then16K/32K context/state/feedback;
  corresponding original BF16 CPU/ROCm/Vulkan full-model routes are missing.
  GGUF, synthetic operators and finite other-model proofs stay separate. Local
  Renoir/gfx90c launch/recovery hold remains. Performance and27B follow this
  correctness sequence; earlier finite timing facts remain historical.

- [ ] **Next one short-HF unit, then matched benchmarks:** both approved .8B/2B
  sources, canonical/ragged47/57/62/67/72 plus genuine cached feedback, original
  active8/caps and existing worker. Stage generic bounded storage/liveness,
  checked runtime logical views/epochs, complete lowerer access/tap ownership and
  pooled primitive scratch; current metadata planner alone grants no alias/fit.
  Preserve old source/precision/native gates. Benchmark the whole qualified short
  matrix together, then extend long contexts; unrelated27B/Gemma continue.

- [ ] Actualcanonical47projectiondiscovery1 completed original PLAIN+OBSERVED/source/ownedcleanup, but exactcommon state.recurrent.after call0 differs. NewOBS cumsum/KKT/H/output selections differacceptedreference1; selectionvariance is verified, specificcause unproved. Independent actual metadata identity/layout gate now passes separately; no fullmodel/packedargs/native/perf acceptance.
- [ ] Qualify actual canonical short47input/max8output/EOS248046 and ragged57/62/67/72 prompts; exact source/profile/numerical schedule and original all24/all42/fullV/actual sampler. Extend genuine rotary/ABI/control coverage as required, then original worker/HTTP and C1/2/4/8. Old GGUF diagnostic shapes do not grant HF parity.
- [ ] Distinct native2B source opening/2048wide ordinary+dualRMS/projection+6144MLP/head/970window tied table+4096B source-row actor. Actual2B prefill PTX differs in cumsum, scaled-dot KKT, recompute W/U and chunk output; matching GDN geometry and different cache keys are not an execution permit. Preserve actual reference3/source/relative5GiB boundary; derive physical fit, then same fullmodel/natural/fault/serving closure. Matched short benchmarks, long contexts and dense27B follow actual parity. End-to-end benchmarks remain unexecuted.
- [ ] Investigate actual2B discovery2 PLAIN outlier: both lanes finish/source/ownedcleanup pass, OBSERVED matches acceptedreference3, but PLAIN first differs at call2/layer8 recurrent state and branch/residual, then consumed downstream/fullV. Conv.after is only its last3 cache rows; no proof all upstream conv outputs match. Ordinary layer0 RMS10boundaries/565248B match independently. Fullmodel discovery remains unaccepted; source audit confirms timing-based autotuning but no specific cause; unchanged PLAINrepeat1 completed with exact reproduction. Independent RMS leaf reference accepted after complete source/IR/byte gates (565248B boundaries/sourceembedding,4096B gamma); native2048 component physical comparisons/faults/fullgate20 now pass separately, explicit parent-failure boundary retained. Unchanged PLAINrepeat1 reproduces discovery2PLAIN exactly across113713152all42+11168652common+6117576final+565248RMS B, still548/21/3different records versusOBSERVED/reference3. Python-only actual selection2 diagnostic now completes18records/lane and strict source/common/final/prior/all42/RMS gates PASS despite four differing selected stageconfigs. Different configuration alone is insufficient; the earlier reproducible outlier remains unresolved.
### Binding continuation — 21 Oct 09:30 UTC

- [ ] Native continuation: genuine47 current-root/position/provider/cache coverage, cached2B histories and whole-model admission remain open. Isolated2B QKVZ/BA phase51 and actual six-node source prefix/GDN phase52 are accepted below; initial1/64 stops before GdnOut. Original full24 permit stays guarded.
- [ ] Current original2B KKT causal leaf1:29frozenchildren/23pure guards, actual original source/ownedcleanup and ordinaryRMS565248B pass. Four KKT configs/two repeats produce bit-identical A/F32+Ai/BF16 (all72comparisons0), but every solve uses the SAME2warps/4stages selected kernel: this does not compare solve variants. Strict original model reference still FAILS; current run reproduces prior PLAIN outlier byte-for-byte131564628B/27files. No tuner override or failure waiver; KKT config alone does not explain this case. Physical allocator peak remains unknown.
- [ ] Canonical47 failure narrowed in parallel: three separate PLAIN runs share the same all42 record differences; their OBSERVED lanes match acceptedreference1. Original late-H pair1 now reproduces oldbad PLAIN/good OBSERVED actual state bytes under healthy source/owned cleanup; original raw comparison remains FAIL. Inputs to H already differ: W59BF16words, U9BF16words (token34/head4); K/G/H0/history exact, Vnew=U, finalHT1002F32words differ. Later failed-pair solve-counterfactual1 directly captures equal operands/F32A and first solve.Ai differences, below. This earlier late-H capture alone did not localize the cause.
- [ ] Post-recompute47 investigation: attempt1 observer refused copied callable-grid assumption; original caller uses literal(1,16), failed attempt/cleanup retained. Narrowv2/28guards/peer review +48files/33parents/21runtime/3historypins PASS; actual attempt2 source/owned cleanup and original pair/common/fullV/all42 gates PASS. Seven actual K/V/beta/G/Ai/W/U records872320B/lane all equal good35; neither lane reproduces badW/U, so no historical cause/fix. Same-input original solve/recompute counterfactual proposed to test the actual observed warp2/warp4 solve selections without production tuner mutation.
- [ ] Repair47 exact arithmetic binding at existing provider/preparation seam; authenticate declared candidate and actual original code/ABI/launch histories, qualify finite owned solve variants, then connected full47+cached histories. Broad geometry/source equality cannot establish byte equivalence across two proven unequal solve implementations. No tuner forcing, expected-word selection, tolerance relaxation or failed-parent waiver; all18 GDN layer/eight-call identity coverage and fullmodel gates remain open.

- [ ] Retired2B postAttention1 parent gate remains CLOSED: bothlanes healthy/newlayer0pairedboundaries/source/native14op PASS. Fresh L8 pair3 source/lifetimes/full37paired archives verified after22observer+5host-schema guards: dual/RMS/QKVZ/BA/fullConv/preparedQKV/coefficients/cumulativeG/KKT A exact; FIRST solveAi14BF16differences, W96/U17/H2048. Actualsolve configs2warps/3stages versus4/4 and fullPTX differ; currentHT hashes reproduce prior same-lane split. Its original fullV/all42 failures remain fatal, RMSPASS. Separate new original MLP/ACT reference success and fixedOBS-only component successor do not accept this failedparent. Retired same-input originalsolve/cross-recompute leaf3 PASS: same actual794640B inputs; solve2warps/3stages reproducesPLAIN and4/4 reproducesOBS, Ai14/W96/U17 word split exact under BOTH recompute8/3 and8/4, twice; all12 returned completePTX/cachehashes equal actualoriginal variants. This isolates that split to solve configuration; it does not repair the original parent or prove earlier uncaptured inputs. Previous72 comparisons did not vary solve configuration.
- [ ] Next: all24/all42/fullV/feedback/cached47 histories and workerHTTP parity. New original2B MLP+activationcapture1 passes strict original common/fullV/prior/all42/RMS/postAttention/MLP reference gates and captures two6144activation packets; ROOTpostvalidation/native2B path/fullmodel remainpending. Earlier failed postAttention parents remainfailed; predeclared fixedOBSpost1 successor target unchanged. MatchedC1/2/4/8 benchmarks follow parity, then longcontexts and27B.
- [ ] Post-parity overhead follow-up: consider immutable GdnArithmetic same-object pointer shortcut before structural fallback; source-valid review only, no measured speedup or code change.

### Resumed continuation — 21 Oct

- Latest owner order: genuine .8B/2B vLLM source/state/full-model parity,
  then benchmarks, then qwen:27b. Timings held; layer0 cuts are component proofs.
  Current ROOT checklist.
- Earlier captured-image unit: combined CUDA/Vulkan/portable strict Clippy
  passes;20 focused GPU host tests and4 pure vendor captured-image tests pass.
  All15 original source-weight projection leaves compare638112 BF16 words
  exactly across19 native launches; captured operands are explicit leaf inputs.
- Connected five-call GDN run2 PASS3117216BF16+2100368F32 exact,15 native
  projection calls/19 kernels+50RMSstages+48GDNlaunches. Source-only operands,
  computed independent cache continuations, unchanged sourceW, host0 and original
  process/group/reap/EOF cleanup. This proves the GDN block, not decoderMLP/model.
  Failed run1 retained: helper512MiB host cap too small; derived peak533.94MiB
  from authenticated1MiB row windows. Caller-only576MiB cap; GPU caps unchanged.
- Original post-GDN oracle1 both owned captures complete and clean. Validator1
  wrongly assumed `_to_copy`; preserved failure. Separate validator2 and8fault
  tests PASS actual14 `aten.to.dtype`/arithmetic ops. Full153 prior records/
  25489440B unchanged; newplain/observed15692292B exact. ActualF32sum has30389
  nonzero-low16 words; BF16 outputs independently captured. Intermediate casts
  retain metadata only. ActualMLP10publicGemmEx calls observed; subsequent
  native ABI and leaf comparisons are recorded below.
- Connected fused residual/RMS run2 PASS3258528BF16+2171024F32 exact across
  all5calls, including actualunroundedF32sum and bothBF16outputs; sourceW
  unchanged, computed inputs/cache, host0 and original owned cleanup.28focused
  hosttests pass including7newstructural checks. Run1 retained: ROOT helper
  stale mode guard refused before arithmetic; helper13 fixes that guard.
  No full decoderMLP/model/serving qualification from this component proof.
- NativeMLP discovery1 and argumentcapture1+offlinevalidator3 pass10public
  GEMMs/13launches/6reflectedlayouts/180events,166resources/191138520B and all
  originalclosures/cleanup. Retain validator1/2 failures: valid unlaunched zero
  occupancy probes; two previously unclassified workspace clears. Newv3+9fault
  tests proves ordered32/64B zero-writes atworkspace0.8occupancy/control fault
  tests pass. Exact packed arguments and seven Rust templates now match all
  original assets. Actual standalone MLP run1 PASS565248BF16 words/10calls/
  13kernels/two real native32/64B clears; original W/input unchanged, host0
  and original owned cleanup. Captured inputs are explicitly leaf operands.
- Reserved typed residual/RMS+source-row metadata integrated:9coretests PASS;
  CPU/default/GPU execution stillUnsupported. Newfaultsource strict combined
  Clippy4 PASS and31focused GPU hosttests PASS. Actual earlycancel adds no CUDA
  driver/admission; pressure refuses beforebuffers/H2D/native and endsunfenced0.
  Unknown/latecancel each retain actual5completionowners/236handles/30readbacks,
  source/fusedprivateowner/native64MiB; pending1/fenced128MiB,0Ready/compares.
  Ten fused stages submitted forunknown,0forlatecancel; no completion/final0.
  Freshpositive postnorm3 undercurrenthelper15 passesall5fullcounts/host0.
- Required isolated full scripts/check.sh gate2 PASS1288Rust/0fail/76ignored
  across257invocations;18Python/release/installer/shell/Nix gates PASS. This
  covers core/postnorm/fault source, before new MLP/activation/connected code.
- Actual activation discovery/arguments1 PASS5launches/65events/one32BABI,
  source320/fullV/activecache/plain-observed closure and owned cleanup. Eight
  recorded-ABI faulttests and exact static assets PASS. Selected resource901664B
  is separately pinned; no loader-input/carrier/derivation equality claim.
  Native activation leaf1 PASS247296BF16 words/5calls/5kernels, input unchanged,
  host0 and original buffer/event/envelope/process cleanup.
- Current new source: vendor clear+activation hostcopy13 PASS18puretests;
  strict combined CUDA/Vulkan/portable Clippy6 PASS. Connected layer0 MLP code
  now reuses one set/5flights/computed cache and producer leases; distinct closed
  7image/12function/21record policy preserves old6/8/19 default. New144MiB
  provider/640MiB helper scope is source-budgeted, not a hard driver/RSS bound.
  Actualconnectedlayer0MLP1 PASS4071072BF16+2171024F32/5flights/37native/
  50RMS/50fused/48GDN/10MLP/5ACT/2realclears; sourcecomputed operands/cache,
  sourceW unchanged, separatecarriedresidual, host0/originalownedcleanup.
  Activation+MLPclear cancel/pressure/unknown sixfreshprocesses PASS: early
  cancel noCUDA/newadmission; pressure beforeH2D/native+host0; unknown retains
  actualimage/program/source/leases/native64MiB, pending1/fenced128MiB and
  externalhost112MiB or216MiB+192B;0Ready/readbacks/compared/no final0.
  Connectedwholeblock4faults nowPASS: earlycancelnoCUDA/host0;144MiB pressure
  beforeH2D/native+host0; latecancelafterGateUp+ACT versusunknownafterDown
  native6/8, both retain253handles/8owners/7images/21records/native64MiB/
  pending1/fenced144MiB/382041480Bhost. Active3MLPbuffers/oneCallowner stay;
  prepared15 is reported separately.0Ready/compared/no final0/sync/unload.
  Freshconnectedpositive2 andoldpostnormpositive4/unknown2 regressionsPASS.
  StrictcombinedClippy8 PASS;61componenttests and fullgate3 PASS:1288Rust/0fail/76ignored plus18Python/release/installer/shell/Nix.
  Combined strictClippy7 PASS; vendorhostcopy14 PASS40puretests including7new
  policy cases and original ownership/clear/cache guards. Firstattention
  reference capture1 PASS27095520B paired bytes, source320/fullV preserved,
  actual5eachFA2/fusedQK/KVupdate/implementation calls, layers1→2→3 branch/
  residual/state/KV continuity. Reference only; no replay/model permission.
  No whole-model/default/serving qualification.
- Actual captured-Out2 abandonment1 passes original retention/fence/pending1:
  source/program/image/native64MiB retained,0Ready/compared words. Process exit
  is not physical completion or final0 proof. MLPcollector build1 failed missing
  CPUparser dependency; retained. Freshbuild2 strictDLL51968B/13SHA+parser/scope
  hostguards passes; bothbuilds CPU-only with originalcleanup, no runtime proof.
- Prior full gate1:1279Rust/0fail/76ignored/257invocations plus18Python and
  release/installer/shell/Nix PASS; superseded by gate2 above. Repeat the complete
  gate after the current connected/fault source phase.
- All4 original short-profile untimed policy/quality preflights complete; wire
  outputs differ. No numerical/functional parity or accepted timing result.
- Bounded768/1024 helper release build and2 host tests pass; long GPU checks
  remain unexecuted. Production capacities256/512 unchanged.2048/4096 tiling
  is staged only;8K/default bulk/whole-model vLLM parity remain open.
- New unit is isolated; MAIN source composition, full gate and physical model/
  state/cancellation qualification remain required. Root README and paused SiLU
  work preserved. No commit/push/download/recovery authorization added.

- Subsequent ISO typed-native provenance/physical BF16 storage unit:127core and
  20resident host tests PASS; strict combined CUDA/Vulkan Clippy10 PASS.
  Same-original-window model metadata/source-owner unit:51host tests PASS,
  1trained-model integration ignored. These are metadata/ownership evidence;
  both real F32 source/state/abort regressions now PASS; full gate6 PASS1301Rust/0fail/76ignored plus18Python/release/installer/shell/Nix.
  Typed GDN/session lowering was subsequently linked in ISO and physically
  checked below; ROOT caught its ordinal-vs-actual-layer domain mapping error
  before execution.
- New storage unit physical closure in ISO: .8B/2B fullV/all42state/trace,
  restore/staleReady/greedy/concurrent roots/lastsnapshot→final0 PASS. Both actual
  aborts retain1624/1519 originalhandles and4GiBfenced envelope respectively;
  nonzeroprior/canonicalfutureKV/root exact, noReady/recovery/final0. H17 stale
  suffix-count expectation from earlier CUDAfusion was corrected at its test
  source (actual12bothCUDA, legacy17/15 retained); no numerical assertion relaxed.
  MAIN composition and new typed BF16 GDN execution remain pending.
- Actual first-attention driver discovery2 PASS25scopes/30launches/13layouts;
  45typed pointer queries/5dynamic-shared setups/3output copies, no unknown
  operations/refusals. Both original processes/cleanup and27095520Bpaired
  reference closure pass. Native argument capture1 preserves both originalprocesses/cleanup/paired
  closure but genericsemanticvalidation refuses newKVowner/29extra pointers.
  Offline QK/KV6tests andFA4tests PASS. Fresh semantic-v3 validation1 and7pure
  guards PASS all actual sourcefields/29private pointers/3copies with no typed
  refusals; original owner/context/image/reference guards retained. Native
  arithmetic/replay/model/performance remain unqualified.
- Fresh bounded availability audit: pinned original .8B/2B/27B HF sources all
  present; held regular FDs/extents, headers/index/EOF and small-sidecar SHA
  checks PASS. Weight payload SHA values were not freshly rescanned. Queued27B
  is Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, managed
  snapshot98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e;
  prior not-downloaded prose is stale. No acquisition gap; actual2B/27B native
  shapes and full42/112-domain execution remain open. Order stays parity,
  accepted benchmarks, then27B; no new downloads.


- Same-engine initial typedGDN1/64 physically PASS:20512/1312768BF16 +
  280576canonicalF32 each, exact all42prior/40carry/sourceW/status/final0,
  source-computed operands; frontier0/logitsNone/no model publication.
  Pre-cancel/pressure/unknown/true latecancel PASS; actual148leases/96state
  buffers/112readbacks retained,192MiBfenced,0Ready/compare. Helper supplied
  wrong six-image set in first failed attempt; corrected at caller to exact2/3
  and preserved512MiBcap. StrictClippy/defaultVulkan/purecohorts PASS; fullgate7
  PASS1307Rust/0fail/76ignored plus18Python/defaultrelease/installer/shell/Nix.
  Currentoldconnectedfivephase regression PASS4071072BF16+2171024F32,host0.
- Reviewed wholelayer0/prefix0..2 linked ISO only;136core tests,76component
  tests, strict combinedClippy3 and fullgate9PASS. Actual1/64-token complete
  layer0/prefix3, all12faults, source six-recipe regression and oldGDN/MLP
  checksPASS; exact scopes above and in ROOT checklist. No partial-prefix
  publication establishes a token-advanced model RootBinding.
- Actual final-head reference1 FAILpreserved at observer selected-row check;
  original cleanupclean. Corrected actualsample observer2 physicallyPASS:
 14finalnorm ops, unroundedF32sum, tiedBF16head/fullV/newV1forcedsampler,
  8025268pairedfinalB plus all153old25489440B unchanged. Originalbothowned
  groups/container/reap/EOFclean. Subsequent head5native discovery1PASS;
 160Bgemv2T fullpacked fields/nativearithmetic stillpending. Forced353fixture
  evidence leaves naturalgreedy/fullmodel/serving/benchmark gates OPEN.

### Bottom-up F32 repair — 20 Oct

- [ ] Qualify original-row Q4_0_8x8 QKV/Z using existing source projection math
  against native fields6/38 before changing any equation. Native operands are
  CPU_REPACK Q4_0, distinct from Q8_0/Zen BLAS; actual inner Q4 dispatch is
  source-derived, not freshly instrumented. QKV M6144 needs separate closed
  geometry; do not raise tinyBLAS limits. Then compose existing convolution,
  SiLU and grouped Q/K normalization with retained raw6144×3 history.
- [ ] Nonzero cached-prior, live producer, full temporal/default-bulk route/
  profile/state binding and default8K qualification. Retained native bulk64
  versus AR1 upstream inputs match2097152 words plus1572864 four-tap operand
  words; that comparison is not a Rust producer proof. Current
  Q/K/V/prior/Z remain explicit observations; gain lacks separate capture.
  Sliced CPU proofs confer no complete-model/vLLM or whole-host RAM qualification.
- [ ] MAIN full formatting still flags only the preserved SiLU draft
  `resident_program/silu.rs:91`; bytes match its pre-existing checkpoint.
  Do not alter another owner's draft.

### Remaining qualification

- [ ] **vLLM parity remains open:** implement and physically qualify its own
  CUDA arithmetic/cast/layout profile; complete initial/continued prefill and
  cached-decode GDN under that profile; close full .8B/2B/27B logits/state and
  long-context gates, then matched default/warm/concurrent serving performance.
  Current GGUF CPU operator proofs and historical cold-eager TTFT observations
  establish no completion percentage, cross-engine equivalence or new speedup.

- [ ] **Required three-model correctness gate (owner,20 Oct):** resolve
  independent original-source CPU8K GDN divergence for BOTH original
  Qwen3.5 models without loosening tolerances or changing declared source
  arithmetic. This is required alongside original Qwen3.8-27B correctness,
  matched serving/model benchmarks and shared-engine performance work.
  Short-context CPU/B1/native exactness and closed original-HF operator
  proofs do not close this independent GGUF long-context issue. Recover
  exact raw teacher prefixes and pinned native arithmetic/chunk settings,
  locate the first state/stage discrepancy, then rerun independent long
  context and the accepted short corpus after any implementation fix.
- [ ] Extend genuine resident GPU context/corpus qualification beyond the currently accepted 512 consumed tokens, including capacity/window/padding/replay boundaries.
- [ ] Run genuine whole-model 16K/32K CPU/GPU gates only after prerequisites; functional 8K success is not independent long-context numerical closure.
- [ ] Keep internal full-logit/all-state/trace bit parity distinct from independent native-source stage/top20 comparisons, including the known 2B 56 signed-zero distinctions.
- [ ] Broaden prompts/tokenizers/precision profiles and sampling quality only with independent oracles, exact history and explicit qualified ranges.

- [ ] Diagnose identical teacher-forced prefixes512/1024/2048/4096/8192 against pinned llama.cpp0.6.0/build11429 `d812350`, CPU/F32 KV and Flash Attention off. Fix the physical microbatch/chunk/arithmetic schedule and compare per-head GDN state, gain/beta, quantization and AR-versus-bulk recurrence; distinguish replay correctness from arithmetic.
- [ ] Compare native ubatch1/64/256/512 only within bounded feasible runs; the historical full ubatch1 capture did not finish. Use raw token IDs to avoid incomplete UTF-8 HTTP rows. Recheck short corpus, layers, state and actual8K after any fix; retain original functional0.45 shared-top20-logprob/0.05 top-token-probability limits and strict source-bit operator gates.
~~~~~

#### pipeline-composition

[.agents/plans/pipeline-composition/TODO.md](../plans/pipeline-composition/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

### Phase 1 — source, semantics and executable lowering

Contract: [closed regions](REGIONS_AND_PROFILES.md#source-ingestion-semantics-and-executable-lowering)
and [full plan, foundations](../FULL_IMPLEMENTATION_PLAN.md#1-foundations).

- [x] 687d9a24/06df027f/43928332/f4e09428: shared complete parameter binding/
  materialization and original initialization-owned transient staging.
  Retain sealed source/descriptor and device lease, not upload backing;
  preserve Original/BF16 RNE/F32Exact, padded portable layout, original
  logical Write, completion/quarantine and direct resident access.
  Native full-allocation parameter selection rejected for padded views;
  native matrix/page primitive retained. 30 artifact + 3 conversion tests,
  actual CUDA exact B1/B4/all42, cancel/retry and host staging retirement,
  HIP native V2 C1/C8 replay/retirement pass. No new performance claim.
  X2 HIP portable typed slice 1024/2048 matches existing CPU/PyTorch
  references and original retirement (test-only typed refusal correction).
  Full isolated gate: 2393 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.
- [x] Bounded SDK-free optional compiled-provider scaffold 3ca16abd/a53a3446:
  direct ordered original region operands through RegionSource, exact
  compiled implementation selection and prepared source/plan/scope,
  combined original call/physical shape. Reuse existing state, admission
  and completion owners. Graph-only preparation, native CUDA/HIP shared
  cold matrix binding and actual C1/C8 replay/retirement pass; no SDK/ONNX
  or second IR. Capture code unchanged, no new capture/GGUF physical run.
  Full isolated gate: 2394 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.
- [x] Bounded Qwen source/format/task eligibility through existing SDK HF/local
  registration (8eb17bc2). Authenticate original HF source before selecting
  task/arithmetic; share owner and reservation. Shared approved snapshot and
  GGUF format/family/geometry checks retain actual descriptor authority. Real
  CPU 0.8B/2B cached/direct/HF-import exact comparison, CUDA HF C1/GGUF SDK and
  HIP V2 C1/C8 pass with original retirement. Broader family/codec/task support
  remains open.
- [x] Ordinary Linux CUDA physical pre-Client admission (9ae6dd1e/e06213a5):
  shared original preadmission owner, exact PCI selection/adoption, live clamp
  releases only unused cold credit, no duplicate resource authority. Actual HF
  peer refusal/retry, pinned live fit, CUDA HF C1/GGUF pipeline+unload
  and HIP V2 C1/C8 pass; general portable/bootstrap and UMA gaps remain.
- [x] Bounded host/local-VRAM cold observation through original arbiter
  (cbd2c119/197c2e26): shared host backing across existing scopes, visible
  cgroup-v2 and current cold fit, actual HIP local aperture/driver constraint.
  Real HF/GGUF CUDA and native HIP C1/C8 and 32k refusal pass. No additive
  UMA/VRAM/GTT or new lifetime/physical guarantee.
- [x] Bounded ordinary Linux HIP / guarded native Vulkan admission and
  same-domain placement (a6548863): actual PCI/local fit and original
  lease adoption, exact guarded Vulkan adapter, no inter-domain transfer
  for equal declared roles. Actual shared HIP/Vulkan healthy/unknown and peer
  refusal/retry; no cross-context import or transfer permission.
- [x] Bounded native GGUF CPU committed persistence (1d5c4ada):
  optional production v2, actual source/geometry/numerical identity,
  original layer body, admitted imported state and atomic bounded IO;
  real 0.8B/2B restore/continuation exact, corrupt/source/budget refusal
  and stale attempt/last reader retirement. No new publisher or prefix grant.
- [x] Bounded native HIP V2 committed contiguous F32 persistence
  (804d4882/d9b25205): original semantic revision, exact prepared profile/
  layouts, admitted snapshot/typed native-plane transfer/root pool/Ready
  and sole publication; real HF 0.8B fresh-process exact replay and unknown
  upload retention/fence. Other layouts/providers remain unqualified.
- [x] Bounded source-declared serial language preparation (ebda04c4):
  actual graph-selected local GGUF geometry or single approved HF snapshot,
  explicit policy, exact original registered aliases, canonical source
  reuse and atomic original router/plan publication. Binding/pressure
  rollback, unused source exclusion, actual CPU 0.8B/2B mismatch/retry/chain,
  CUDA three-stage two-owner GGUF and native HIP HF alias chain/C1/C8
  plus retirement pass. Manual loaded binding remains distinct.
- [x] Bounded common model/plan SDK task and controls (b25b5c02):
  original router/receiver, polling/cancel and final-stage observations,
  structured refusal and selected owner/config projection; actual CPU,
  CUDA and native HIP language consumers pass.
- [x] Bounded shared ordinary cold GGUF source selection (7987f70a):
  direct CPU and SDK/pipeline local/immutable-cache selection, held
  descriptor, actual family/target/context, original admitted source and
  exact snapshot observation; actual cached CPU/CUDA SDK/reload/chain
  and mutable-ref refusal, direct selected digest, local CPU/CUDA and
  native HF HIP V2 C1/C8 pass.
- [x] Bounded original recorded/selected region observation and same-context
  CUDA compatibility (8e3b8993/33118f16): actual original plan and retained
  native projection, typed ports/state/requirements, cold queue/resource
  and dense copy compatibility; existing original flight completion and
  quarantine. Actual CUDA resident/streamed B1/C4 exact, GGUF chain,
  HIP V2 C1/C8 and physical bridge refusal/interrupt pass.
- [x] Bounded named Linux Vulkan original registry reuse/admission
  (3b5a520d/fc38db03/e1decff5): exact existing Client or atomic original
  factory, PCI/local fit and lease adoption; actual RADV cold peer
  refusal/raced/warm reuse/retirement and healthy/unknown shared
  physical tests pass. No second registry or foreign device import.
- [x] Bounded actual captured-owner observation (ce83cc18): original
  profile, source/stream/receipt and accepted replay count, actual cache/
  pin/service facts and successful native/graph cohort selection. Actual
  Qwen GGUF CUDA B2 fullV/all42, fallback and trusted retirement/replacement,
  unknown retention/fence and native HIP V2 C1/C8 pass. No new graph
  eligibility or production selector.
- [x] Bounded coherent host-mapped producer (14bbbd48/5d952364/5a7535e7):
  exact original Vulkan mapped backing/view, original range Write/queue/
  actual prior completion and Ready, no staging fallback. Actual GPU
  full/subrange/neighbor equality, one backing charge and retirement;
  wrong/foreign/duplicate/HIP refusal, portable healthy/unknown pass.
- [ ] Extend qualified physical interop, other resident formats and
  broader shared host-visible GPU backing (device-write host read,
  foreign buffers/streams, aggregate UMA fit). General
  DAG/media/context authority, mixed backend/multi-source HF loading and
  pipeline transport activation remain unsupported. Continue source lifecycle/placement only through real
  consumers. Keep selected shape
  bands and typed ports, no naked
  scope or implicit retry. Contiguous text invocation/producer ports and the
  whole-text prepared boundary are implemented above; arbitrary explicit
  position tensors and host/IO effects remain unsupported. Extend
  stateful regions only with actual qualified state layouts/bridges:
  independent partial execution, committed-frontier conversion/recompute and
  arbitrary state schemas remain open. Native and captured consumers retain
  original source/numerical/state authority. Graph-only preparation may
  lower supported native semantic regions directly, without ONNX.
  Extend the bounded same-context CUDA managed-private/secondary-stream
  bridge only for real consumers: opaque external allocations, cross-device
  or cross-runtime transfers, other-backend completion and capture remain
  unsupported. No implicit copy/synchronization or independent publisher;
  no additional IR, allocator, scheduler or compiler framework.
- [ ] Keep external compiler integration and ONNX import out of the foundation
  dependency graph. The concrete MIGraphX/TensorRT direct-lowering adapters
  and optional graph import are tracked in
  [Phase 6](../FULL_IMPLEMENTATION_PLAN.md#6-optional-compiled-execution-providers--after-native-parity);
  do not activate them before the ordered native backend campaigns.

### Production/test separation — 26 Oct

- [x] Rules/review convention landed3612ecb; no new placement-policy tests.
- [x] Source checkpoint1f08e55: ordinary text loader uses shared rotary initialization and configured
  span; exact read-only native binding extents own upload/resource costs. Move
  actual test-only reporter/helper to Rust tests; preserve executable identities.
  Strict CUDA/Vulkan Clippy,288 affected host tests and complete isolated
  check.sh PASS0; original group/reap/EOF complete. No fresh physical acceptance.
- [ ] Finish remaining qualifier/fault and captured testcase dispatch boundaries
  across model/GDN/native paths. Parametric GDN source proof/design is ready;
  actual runtime implementation and source/state/physical validation remain.

### Model containment and naming — 26 Oct

Contract: [structure and naming](STRUCTURE_AND_NAMING.md). All lanes GPT-6.1
Sol xhigh. User requests real source refactoring across .8B/2B/27B/Gemma4 before
new .8B48–50/long-context/CPU-HIP-Vulkan work; full27B/Gemma model suites waived
for this refactor, not marked passed. Existing engine/ownership/numerical gates
and local gfx90c hold remain.

- [ ] Extend source-bound .8B qualification to fresh47–50-token prompts, genuine
  long contexts and original BF16 CPU/HIP/Vulkan routes. Existing cached
  frontiers48–50 and source fixtures do not establish those capabilities.
- [ ] After source-bound correctness and legitimate source access: current
  independent B4 physical/CPU suite, then optimized release +quiet same-attempt
  C16 for both small models; then trusted x2 original27B full-window capture
  under its remaining gates. [l5 benchmark container termination](../cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
  now has a supported cleanup-escalation inference; historical signal/OOM proof
  remains unavailable. No failed scope or capture gate is waived.

### Shared HIP / model composition checkpoint — 24 Oct

- [ ] Natural independent-reference and explicit Gemma row-hit/transfer scopes;
  no public serving, current source21 x2, general-fit or performance grant.

### Model optimization reconciliation — 24 Oct

Input: Qwen27/Gemma4 audit,
20Qwen/20Gemma/15shared source comparisons. Neither family has full applicable
vLLM optimization coverage; source113 remains distinct from qualified execution.

- [ ] Map each applicable strategy to existing primitive→model operation→family→
  model/profile owners: shared matrix storage/layout, compact outputs, prepared
  recipes, temporal work, pages/COW/prefix, graph ownership and target verifier
  once; Qwen GDN/state and Gemma PLE/KV-sharing/liveness select eligibility.
  No second registry/IR/runtime or per-token feature search. Reuse map/callers,
  source/math/backend/phase limits and complete costs precede profile selection.
- [ ] Preserve distinct numerical strategies: source113 CPU-order BF16 versus
  BLAS/TensorCore/split-K, packed casts and explicit lossy codecs. A common
  operation does not share its source permit, arithmetic grant or StateRoot.
  Genuine N1→B4 cross-width diagnostic first differs at QKVZ2; GdnOut7 has a
  separate projection difference even with exact input. Original same-prior B4
  comparison now passes all15transitions/30plain+observed/fullstate/fullV/24sums/
  natural bits, with genuine HTTP N1→mixedB4/refill separately exact. Explicit
  compositional proof, not an independently generated original public trajectory
  or universal N1/B4 bit equality. Preserve distinct strategies/source permits;
  no production reference imports, weakened limits or cross-width grant.
  Astra contract review.
- [ ] Use temporal/ragged pipeline liveness for Gemma E2B/E4B shared-tail fast
  prefill; retain requested prompt logits/taps and every future KV dependency.
  It is inapplicable to12B/26B/31B. Request B4 is not temporal prefill.
- [ ] Adopt source-bound phase selection for2B cachedB4 through the existing
  family/native adapter: one selector governs geometry/storage/inventory,
  native/GDN/RMS definitions, readiness, input admission and scheduler. Genuine
  N1prefill/partialfallback; unsupported2BinitialB4 refused before preparation.
  Derive width4 root18 from actual8current+4candidate+2Pending+2snapshot+
  2displaced, preserving sole retained capacity and physical readers. Exact
  selected-phase costs within existing4608MiBprovider+512backend/4GiBHOST;
  authentic2B native/RMS/catalog and same-prior numerical proof required.
  Guarded source13 adoption now includes the shared model foundation and2B
  specialization together. Authentic CPU inventory/reopen reports root18,
  fullhead1,017,118,720B, provider upper4,767,472,640B and HOST4,080,276,698B;
  remaining64,365,568B/214,690,598B respectively. These are complete source-derived
  bounds, not themselves GPU evidence. Optimized13 CLOSED0; original19physical
  scopes and genuine2B15transition trajectory/export/healthyretirement PASS.
  Original2B SAMEPRIOR30plain+observed/8112sections/fullstate/fullV/natural bits
  now exact; first newcached fault fails an unchanged compound retention check,
  last2faults unrun. Fixture-only14 logs full actual snapshots without relaxed
  checks; API/HTTP/timing/full assembled acceptance remain held.
  Astra architecture verdict.

### Owner additions — 23 Oct, Astra high architecture review

Contract: [shared execution architecture](SHARED_EXECUTION_ARCHITECTURE.md).
User permits breaking pre0.1 API corrections now, while preserving the original
source/state/admission/flight/publication spine and previous design intent.
New model integrations must compose the established .8B/2B mechanisms: engine
primitives → shared model operations → family primitives → model specialization.
Lift reusable behavior before copying it; retain specialized implementations only
for concrete source/numerical/kernel requirements. Review actual reuse and callers,
not only matching API names; no parallel allocator/dispatcher/publication spine.

- [ ] Implement the Astra next-native redesign
  through Sol HIGH: source-neutral physical owner plus source-bound services,
  same envelope/queue/ledger/fence, exact model sub-admissions and independent
  source/close/reload lifetimes. No per-model bootstrap/cap increase or source
  equality weakening. Source work isolated while frozen single-source Gemma
  actual qualification and binder316 checks continue.
  Physical13 now integrated MAIN/ISO345 with guarded original parents/modes/
  README; logical564/provider+default strict PASS, Astra architecture accepts/no
  concrete must-fix. Original local required release/full both-model CUDA/state/
  fault/API checks PASS; x2 native3/portable6/rawtransport12 and corrected shared4
  HIP/Vulkan healthy/unknown PASS. Fixture Oracle shadow aliases corrected only;
  production unchanged in345v3. Interrupted original controller and missing
  local13 closure preserved separately from successful fresh replay. Final gate
  pending after coherent contributions; measured release remains316.
- [ ] Extend the original HIP actor's bounded prepared-set lifecycle for multiple
  independently source-bound models on one physical owner. Current actor
  deliberately refuses a second live set/legacy/graph; shared admission alone
  does not grant simultaneous Gemma/Qwen native execution. Preserve exact source/
  arithmetic/specialization identities, original envelope/global fence and actual
  per-set module/flight retirement. No learned payload sharing by code identity.
  Astra selected seam:
  nonzero never-reused logical StreamId through all compile/cache/IO/driver joins,
  immutable source-service Client including internal enqueue paths, maxphysical
  streams1 retained. Cold32/64/32GiB provider/device/host remains a candidate;
  derive quotas from complete costs before bootstrap. The earlier two12GiB
  draft must not force Gemma's resident projections back to streamed storage.
  Current candidate Qwen12GiB/Gemma16GiB plus one4GiBcontext fits the32GiB
  provider envelope arithmetically; complete host/init/scoped-key peaks remain
  to qualify. Qwen9,917,743,073B is model-only; Gemma13,174,234,632B plus the
  shared context gives27,386,945,001B before new metadata. No duplicate context
  subtraction, live cap growth or optimistic compiler-host release. Sol HIGH
  implements; actual multi-set remains open.
  Concrete ABI review:
  private scoped key nests the FULL original KernelId; bounded full-Eq routing
  reaches actual driver lookup despite Command dropping logical StreamId.
  Fixed SingleCompat/Scoped mode preserves original callers without fallback
  mixing. Per-set source/module/admission and global unknown fence remain.
  Astra HIGH draft-source/API review
  approves the bounded direction: shared-only Qwen reload after actual final
  reader/native/service retirement; exact pinned-client preflight with a cold
  Arc/Weak identity, without cache backedges. Sol implements both corrections.
  Cold full-Eq routes and actual family consumers were inspected; completed
  fixes, full costs, checks and two-source physical lifecycle remain unqualified.
  ROOT reviewed the complete scoped-source delta and compiler successor: Shared
  retains up to three admitted8GiB compiler leases on the original persistent
  context (two initial sets plus one reload), including cancelled attempts; model
  unload gives no compiler-cache credit. Reserve before queue submission so a
  fourth ordinary refusal cannot fence a healthy sibling. SingleCompat keeps its
  existing policy. Conditional complete HOST upper33,668,886,252B includes two
  scoped-metadata maxima and128MiB fixture allowance, leaving690,852,116B under
  fixed32GiB; actual costs/fit and two-source lifecycle remain open. Grouped
  GPU-free successor checks run separately; no physical or performance grant.
  Compiler lifetime correction.
  Frozenv4 whole7stage CPU unit now PASS: all3strict,171resident/12core/7compiler
  tests and2actual-type source-expression controls. Actual compiled scoped metadata
  is observed per set and joined exactly, not inferred as a residual. Corrected
  fullHOST upper34,205,757,164B includes separate512MiB supervisor, leaving
  153,981,204B under32GiB; startup checks actual coldplan+fixture+controller.
  ROOT complete source/control/owner review; isolated x2 optimizedbuild active,
  genuine same-actor healthy reload/globalunknown cases still pending.
- [ ] Record Qwen27B's one family traversal through the existing backend/plan
  with explicit MKL arithmetic revision,112logical domains/128ordinary planes/
  fullConv4, before native/multi-model serving. Current scalar-exp/H16/short-HF
  binders refuse; accepted CPU INITIAL1→cached1 proof cannot grant their reuse.

- [ ] Qualify the integrated `TextCallGeometry` extraction and actual Gemma
  consumer. It separates source-bound call metadata from model geometry and
  finite numerical/backend eligibility; six copied-core tests pass only.
- [ ] Move remaining closed family builders/geometry out of core after generic
  semantic consumers migrate. Separate family, numerical and implementation
  identity; retain explicit rounding/reduction contracts and actual shape gates.
- [ ] Use one prepared-model serving adapter for validation/session/accepted
  step/committed output/cancel, retaining the original router/workers/roots.
- [ ] Implement sealed NativeCohort in the SAME node loop: authentic perrow
  record/runtime/prior/candidate/borrowedphase joins through validation, View/
  storage/finite certification and terminal grouped proposals, original physical
  cohort flight/Ready and single all-or-none publisher. Physical188/376 is an
  explicit request axis, not temporal tokens. Call-local body and enforcedmax8
  sessions preserve22root bound. Actual canonical47B4 source discovery passes;
  complete native arguments and genuine Rust188prefill→same-rootB4 remain open.
- [ ] Share immutable recipe/topology/SSA/storage/native candidates inside the
  existing record API; bind small source-issued invocation/root/phase data late.
  Current percall record charge4MiB must not multiply into permanent Bplan
  rebuild/hash overhead. No new template IR or firstrow provenance shortcut.
  Sol18 now integrated MAIN/ISO314selected source paths; Astra HIGH completed
  architecture-only review and accepted with no must-fix. Source/profile/shape
  cache40 retains original host charges; topology/source semantics Arc-shared,
  actual operation/provenance remains invocation-local; warm bind outsideMutex.
  Per-call record bound512KiB, conservative fullcache160MiB. Core201/Qwen87/
  GPU549/default+provider strict PASS. Original source/site/native validation and
  wrapper allocations remain. Both models' complete actual CUDA/state/fault/API
  plus streamed2B faults PASS; .8B quiet C1+70.73%/C4+28.81%/C8−2.58%, singlepass.
  Full assembled gate15 LAST PASS1752Rust/0failed/89ignored/269suites/allchecks;
  314sourcepaths/rootREADME unchanged. No zero allocation/general pipeline claim.
  Architecture review.
  Residual Sol8 binder now integrated MAIN/ISO316: concrete existing ColdModel
  cache40, genuine invocation validation outside lock, original retained
  witness/site charges512KiB each +64KiB owner. GPU551/provider+default strict
  pass; original joint release and both models' full real source/state/fault/API
  plus streamed2B faults PASS. Quiet .8B C1+78.62%/C4+26.67%/C8−1.09%, singlepass;
  six original owner closures healthy. Final isolated gate16 PASS1752Rust/0failed/
  89ignored/269suites/allchecks;316sourcepaths/rootREADME unchanged. Astra
  next-native pass is architecture/planning only; Sol HIGH applies the redesign.
- [ ] Before Gemma HIP merge: retain authentic source/snapshot lifecycle through
  native unknown/retirement; unsafe lowlevel boundary with one validated safe
  facade caller, no safe Any-owner proof. Keep fixed hardware/context/compiler/
  module policy in shared backend preparation. Sol44v5 implements these Astra
  corrections and complete source/state/lifetime qualifier in donor; reachable
  strict/source tests pass. Original frozen MAIN314+44 on x2 now passes full
  seven-case/all35/state/fullV/natural/lifetime matrix and fresh actual unknown
  retention. Guarded Gemma44 integrated MAIN/ISO343; successor shared physical
  owner/serving/performance stay unqualified. Prior316 final gate16 passed;
  next assembled gate follows coherent successor/affected physical checks.
- [ ] Demonstrate one forced ordinary versus optimized region/profile slice
  with joint liveness/observers and device-resident typed stage edges. Build on
  existing region metadata and physical lowering, without a universal framework.
- [ ] Later multidevice/MoE reuse: source/range/codec identity separate from
  physical slot/generation/placement; pin queued/captured/inflight readers,
  charge migration old+new/staging, preserve fairness and complete root shards.
  Backend tuples qualify CUDA/HIP/Vulkan separately. No current sparse,
  distributed or media execution claim follows from this review.

### Owner additions — 21 Oct, resident stages and fusion

Contract: [resident values and cross-stage lowering](REGIONS_AND_PROFILES.md#resident-values-and-cross-stage-lowering--owner21-oct).
Design only; all implementation and acceptance below remain pending.

23Oct shared-engine allocation/boundary design: [pool, layout and transfer APIs](../cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md).
Profiles select finite prepared storage/transfer policies through the existing
engine; model or nested-pipeline boundaries do not create allocator ownership,
copies or waits. Shared adoption remains in optimization/memory plans.

- [ ] Carry eligible stage outputs through typed leased device bindings with
  source/profile/root, owner/device/context/generation/range, layout/extents,
  access and actual producer dependencies. Stage boundaries alone introduce no
  host return, serialization, allocation, payload copy or synchronization.
- [ ] Prepare cross-stage resident handoff, device chains/graphs, exact fused
  regions and explicit bridges through existing ports/providers; force the
  accepted decomposition for comparison. Resolve finite compatible candidates
  outside the hot loop; no new interpreter, tensor runtime or execution IR.
- [ ] Plan joint placement/layout/liveness and admitted scratch/graph/staging
  across eligible producers and all consumers. Qualify caller-owned native
  component buffers and stream hooks; expose hidden pools/copies/waits and
  retain cases where a copy or smaller region improves complete-task cost.
- [ ] Keep qualified intermediates, model state and compact generation feedback
  on device. Use real event dependencies and bounded control/status transfers;
  preserve sampler/grammar, context grants, independent model publication,
  cancellation/fairness and output-credit boundaries. Require typed trained/
  codec bridges between models; graph composition does not erase host decisions.
- [ ] Explain and attribute each required materialization/copy/readback/wait and
  graph split. Compare forced ordinary, resident-chain, graph and fused paths
  under the same numerical/approximation contract, source and output consumers.
- [ ] Prove zero intermediate H2D/D2H payload traffic and no stage-only host wait
  on a qualified compatible fixture; test incompatible bridges/refusals,
  tails/ragged/multiple-consumer/debug/alias, cancel/backpressure/reload and
  unknown completion. Separately qualify trained complete-task results and
  actual physical peak/tails; start NVIDIA, then Strix Halo, without assuming UMA
  implies zero-copy. Appropriate real-source/physical and full check.sh gates.

### Owner additions — 21 Oct, approximation/components/shared policy

Contract: [profile policy and native component reuse](PROFILE_POLICY_AND_COMPONENT_REUSE.md).
These are pending implementation/acceptance tasks, not new runtime support.

- [ ] Support explicitly approximate profiles beyond derived weight precision:
  declared methods/ranges, changed semantics, held-out quality limits and
  permitted adaptive choices; separate variant correctness from original-model
  fidelity. Bind effective variant/state formats into cache/snapshot/graph keys.
- [ ] Permit interchangeable allocator/pool, provider, codec, scheduling,
  residency and transfer implementations under the original ownership spine.
  Define replacement boundaries and old-allocation retirement; test old/new
  coexistence, failure, graph readers, cancellation and unknown completion.
  Replace/rebuild unsuitable modules when real implementations justify it.
- [ ] Resolve one shared versioned configuration visible to participating
  modules, with explicit local overrides, bounded operational observations and
  explainable choices. Existing coordination admits joint batch/graph/draft/
  prefetch cost; test conflicts, stale observations and reload boundaries.
- [ ] Apply audited MIT/Apache static-native reuse first to every implementation
  and harness; otherwise directly port the smallest useful implementation and
  fixtures, establish faithful behavior, then integrate through our contracts.
  Preserve upstream notices; no Python/PyTorch production runtime is implied.
- [ ] Consolidate profile/phase/backend equivalence acceptance: solo/concurrent,
  B1/batched reorder/refill, draft off/on/every keep, fresh/restored/COW,
  ordinary/graph/fused and contiguous/paged. State required bitwise/error/
  distribution/changed-semantic relation; reject incompatible combinations.
- [ ] Exercise the first useful region/profile with one reused or ported
  component and the native correctness harness; preserve the baseline, complete
  state/physical gates and measured complete-request results. New abstractions
  must not delay current parity or require a second execution stack.

### Recursive composition and profiles — owner request21 Oct, design first

Independent [mechanism research](../fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)
is complete; parallel design runs without blocking active source parity/binding.
Existing YAML/DAG validation does not establish nested executable pipelines.
Proposed contract: [recursive regions and profiles](REGIONS_AND_PROFILES.md).

- [ ] Define primitive semantics separately from their kernel implementations;
  typed ports/shapes/source/numerical policy and declared state/read/write effects.
- [ ] Define a pipeline node that may reference a bounded subpipeline: one
  inference's operator/kernel regions and compound multimodal task stages use
  consistent composition laws while retaining their distinct value/frontier types.
- [ ] Define immutable profiles combining named pipelines and permitted source/
  arithmetic/workload/placement strategies. Separate defaults/preferences from
  non-overridable source, authorization, physical and completion requirements.
  A saved profile is not a live SourceIdentity, Ready or allocation permit.
- [ ] Compile hierarchical views into existing semantic/physical plans; legal
  flatten/in-line/out-line, exact region replacement, prepared shape selection,
  graph replay and optional fused kernels. Preserve two enduring representations,
  no new interpreter/runtime/model loop/allocator or per-token plan search.
- [ ] Specify child-region effects/exports, alias/liveness after fusion, late
  source/root/epoch/generation binding, cancellation, backpressure and completion.
  Inner mathematical regions prepare; original session writer publishes once.
  Compound task boundaries must not imply global rollback of already committed
  model/media stages or allow recursive independent publishers.
- [ ] Profile examples: resident interactive, concurrent throughput, long/shared
  prefix, memory-bounded dense27B; future sparse/derived-precision/media/distributed.
  Mark prerequisites, conflicts, unsupported/fallback and actual qualification.
- [ ] Compare minimal efficient kernel paths with ordinary decomposition and
  captured schedules; retain cases where fusion loses occupancy or overlap.
  Distinguish semantic nodes, submissions and actual device kernel invocations.
- [ ] After parity and matched baseline, measure source-only preparation
  (e.g. exact gamma widening/shift) and legal normalization-region fusion as
  early candidates; preserve casts, original model ownership and admitted bytes.
  Compare complete-request cost and actual dispatches before promotion.
- [ ] Review extension drills for a new primitive/model/provider/task without
  unrelated scheduler/API changes; define exact-source/all-state/physical and
  complete-request performance gates before implementing these abstractions.
~~~~~

#### platform-and-release

[.agents/plans/platform-and-release/TODO.md](../plans/platform-and-release/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

User-priority release parity (2 Dec): use one product feature profile,
independent of model and backend selection. Deliver in coherent batches:
- [x] Enable full existing CPU product on both static musl architectures
  (shared CLI `product` feature, independent model/backend selection).
  Actual optimized x86-64/ARM64 binaries built; static linkage and checksums
  verified. Cold startup, cache listing, acquisition preview, daemon
  lifecycle and MCP stdio passed on both (ARM64 QEMU); x86-64 authorized
  local GGUF generation and HTTP inference with joined retirement passed.
  Original Qwen Safetensors CPU route remains unsupported. No model fetch.
  Gemma 4 remains last.
- [ ] Port desktop filesystem/cache publication, cold host admission,
  process signals and authenticated native transport through small shared
  platform primitives. Reuse acquisition, serving and MCP owners rather
  than creating desktop-specific execution stacks. Preserve handle-relative
  traversal, no-replace/exchange publication, private peer authorization and
  joined shutdown. Enable the common product profile when these routes work.
  Shared artifact cache/acquisition, facade and CLI now compile on Intel
  and ARM64 macOS. Release profiles select acquisition. Darwin uses the
  existing POSIX owner with exact directory-entry spelling checks on local
  APFS (both case modes), preserves Unicode bytes, refuses lookup aliases
  for existing entries/mutations, and retains enforced ownership/no extended
  ACL admission. Same-volume local import only. Linux uses direct rustix;
  inventory walks retain native enumeration and binding checks.
  Existing Linux artifact/CLI regressions, strict Clippy and default full
  CLI check passed. Both Mac CPU/product checks and artifact unit-test
  linking passed; the release validator now exercises exact-name local
  publication and alias refusal on the actual GNU/musl/Mac binaries.
  Linux musl smoke passed. Native Mac cache execution remains open until
  the existing GitHub native-runner gate runs. Full optimized Mac release
  rebuild remains open if interrupted at the turn boundary.
  Implemented shared foreground cancellation and native desktop cold memory
  observations; enabled serving in desktop release profiles. Linux existing
  CLI/process/serving shutdown and host-memory regressions plus strict Clippy
  passed; core compiles on all four desktop targets. Both optimized macOS
  artifacts built and checksums passed. Windows x86-64 CPU-serving check
  passed; full Windows distributions interrupted by turn deadline. Ad hoc
  Windows debug link lacked the MinGW pthread archive in its search path.
  Finish standard Windows builds and native serving/lifecycle validation;
  cache publication and authenticated local transport remain open. Windows
  job ancestry and finite macOS process limits fail closed as unknown.
- [ ] Separate optional CUDA attention provider compilation, runtime
  availability and selection. Default CUDA distributions should support
  FlashAttention/FlashInfer without mandatory CUDA/C++ startup linkage;
  load compatible precompiled providers at cold preparation, price only
  selected scratch, retain the built-in provider, and refuse unsupported
  device/shape/ABI contracts before submission. Keep physical and numerical
  acceptance separate from compiled availability.
- [ ] Add dynamic musl Vulkan distributions for compatible native musl
  runtimes; keep static musl CPU-only. Reuse authenticated native service
  attachment to a compatible GNU GPU process for CUDA/HIP on musl hosts,
  without per-operator IPC or mixed libc in one process.
- [ ] Keep Windows ARM64 CPU/CUDA/Vulkan only (explicit user instruction:
  no HIP/ROCm). Windows x86-64 retains HIP. Metal remains a later separate
  backend. Include Gemma 4 consistently and complete its production routes
  last, after the preceding portability/provider work.

- [ ] Owner23Oct: bring Vulkan execution to CUDA feature/correctness parity;
  use ROCm/HIP for AMD including pvl-x2 gfx1151. Vulkan source catalogue
  landed in `19ff059`; the real offline build PASSED on x2 25Oct (v-build,
  1,006.6s, three artifacts) and v-admin/v-bootstrap closures are green;
  V cases are blocked on the v-resident validator/producer field fix
  (PM handoff §2.3) — no Vulkan parity or performance claim yet. Reuse existing physical
  identity/arbiter/service/queue/quarantine. Separate compiled, available and
  qualified source/layout/math capabilities; refuse before allocation/launch
  when unsupported. Preserve gfx90c launch hold and source/SDK acquisition rules.
- [ ] Apply the owner-approved [static-native reuse/direct-port rule](../pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md#reuse-first-across-all-implementations-and-harnesses)
  to all implementations and correctness tooling: exact MIT/Apache file and
  transitive license/NOTICE review, suitable Rust/static C ABI library first,
  otherwise faithful smallest-component port with attribution and fixtures.
- [ ] Prove actual final binary linkage for selected reused components across
  supported targets: native toolchain and ABI/error/thread/allocator boundaries,
  no accidental Python/PyTorch/foreign-server runtime, declared optional device
  interfaces, native fixture/diagnostic support and feature-isolated packaging.
  Statically linked components do not alone prove the entire binary is static.
- [ ] Verify shared effective-configuration explanation/revision handling and
  replacement compatibility across allocator/provider implementations; preserve
  original resource/session/completion authorities and old-reader retirement.
- [ ] Generalize the working typed forward plan into verified effectful semantic regions/task control, closed provider substitution, bounded shape/kernel caches and explicit command/resource legality; no new persistent IR/runtime without a real need.
- [ ] Prove artifact→model→compiled task→coordinator→output and explain-plan for supported tasks, including source-qualified preselected fallback and no selected-GPU-error CPU substitution.
- [ ] Run extension drills for one stateful semantic op, device/provider, non-token TaskProgram, quant/storage/API adapter and optional ParameterVersion/TrainStep seam; future training is not thereby implemented.
- [ ] Finish per-file source/model/license/NOTICE/SBOM policy, malformed-input fuzzing and ownership/security review, authenticated APIs/private caches and qualified driver/device safety.
- [ ] Verify Nix/module/native/cross packages and installer/release behavior on actual Linux/Windows/macOS target access; packaging definitions alone do not prove platform support.
  UX-11D native package realized and physically qualified on L5
  at 3ec574ab (CUDA12.9/ROCm7.2.3). Normal trusted Nix realization
  fetched the declared closure; no lock changes. 28573dc0 preserves
  real registry path patches in shared Crane dependency builds;
  3ec574ab preserves complete declared package source trees. Exact
  source integrity, native release, clean wrapper startup, discovery,
  Auto CUDA original 0.8B generation, precise HIP capacity and source
  refusals, joined retirement passed. The native runtime-discovery work
  subsequently passed CUDA and ROCm physical smoke tests and raw Cargo
  CUDA autodiscovery; the assembled workspace gate passed. The full
  x86-64 GNU release built in isolated Debian 12 (glibc 2.36) with
  Rust 1.95.0; ELF ABI, SDK-free startup and installer checks passed
  (observed GLIBC_2.35, no mandatory GPU libraries or build-local RPATH).
  The eight-asset release workflow now builds on main/PR/manual/tag runs
  and requires matching native startup checks before publishing. All six
  original CPU cross artifacts realized and passed their checksums. Expanded
  target feature policy: both GNU Linux architectures select all production
  features; Windows x86-64 selects CUDA/HIP/Vulkan, Windows ARM64 selects
  CUDA/Vulkan (no vendor ARM64 Windows HIP SDK), both macOS architectures
  select Vulkan portability. Static musl remains CPU-only. Cross builds exposed
  missing Windows resource-compiler aliases, Linux-only source-resident
  module imports on Windows and an unnecessary macOS build-time Vulkan SDK
  requirement; the fixes preserve the Linux source routes. GNU x86-64 and
  musl x86-64 startup contracts, formatting and workflow lint passed.
  GPU-enabled Windows and macOS cross builds succeeded on both architectures,
  with correct executable formats/checksums and no mandatory vendor GPU
  imports. Windows needed a Linux-only captured-route guard; ARM64 GNU
  compilation exposed and resolved C-char signedness assumptions in CUDA/HIP.
  Full-feature GNU compilation checks passed on x86-64 and ARM64.
  Optimized ARM64 GNU cross-link against the Bookworm sysroot passed
  the glibc baseline (observed GLIBC_2.34), standard interpreter, dynamic
  imports and SDK-free startup in the isolated Debian root under QEMU.
  ARM64 musl and Windows x86-64 (Wine) emulated startup also passed.
  The common startup validator checks executable headers as well as runner
  architecture. CI builds each cross target on its own runner, reusing
  existing dist outputs and metadata shared with release-all to bound
  hosted-runner disk/memory. The final six-target Nix aggregate and both
  optimized GNU artifacts realized with the same Rust source; all eight
  executable headers, checksums and version/platform metadata passed.
  Refreshed x86-64 GNU startup/installer, both musl startup checks
  (ARM64 via QEMU), and Windows x86-64 Wine startup passed. Publication
  assembly exercised locally with a stub publisher, including missing-asset
  and wrong-tag refusals. Native GitHub runner validation remains open;
  direct Metal, non-Linux source-exact GPU routes and
  physical execution qualification are separate work. See DEVELOPMENT.md. Ordinary declared build dependency
  fetching is authorized under AGENTS.md; do not disable substitution
  or require new approval for cache misses. Keep locked/offline
  compilation, not unnecessarily offline Nix acquisition.
- [ ] Maintain minimal/default/composed CPU-free feature isolation, one lock/version authority and truthful unsupported capability behavior.
- [ ] Gate bounded compiler/autotune/AOT caches by source/device/driver/shape and retain negative candidates; no unbounded first-request search.
- [ ] Complete reproducible/signing/release policy and fair model/task/quality/performance matrices with cold/warm, p50/p95/p99, memory/energy and uncertainty. Push/tag/release remain separately authorized actions.
- [ ] Demonstrate compatibility/invalidation of operator/task/state/plan caches and bounded change radius before broader platform claims.

- [ ] Before a true zero-copy strided View is enabled, validate contiguity against stored value provenance and test public PlanValue retargeting. Current View physically materializes dense output; retain cached-element and dynamic range guards.
- [ ] Preserve one GPU-library service/queue/quarantine owner and cold generic-plan admission through packaging changes; verify actual final downstream links, not only compiler/type checks.
~~~~~

#### programmable-service

[.agents/plans/programmable-service/TODO.md](../plans/programmable-service/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

### Documentation and prerequisite

- [ ] Retain API-preview labels until the examples' actual public SDK and
  execution capabilities are qualified; remaining package/Web/About metadata
  proposals are separate from the applied README and diagram.

Start with current AGENTS.md, this checklist, service design
§§2–4 and 12–14, the [API contract](API_AND_PROTOCOLS.md), and the selected parallel lane below. The provider design and acceptance remain in [model acquisition](../model-acquisition/TODO.md) and
[CLI source discovery](../cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md).
Source-provider definitions and shared orchestration live in the SDK facade
and Service. Retain execution-provider contracts in their original layer;
extend these existing owners rather than adding another registry or UI-private SDK.

PS-F1 and PS-F2 are accepted on their supported native scope, including
prepared-region host advisories and committed CPU checkpoint compatibility.
Durable recipe recovery uses fresh authenticated owners; keyed CPU preparation
retains outcomes and safe unstarted reconciliation. GPU epoch recovery remains
unadvertised and does not gate CPU/no-submission recovery.

Live CPU registration, complete admitted-composition retention, guarded serial-task
activation and durable publication/reconciliation are accepted with the actual
source lifecycle and final assembled gate. The bounded common foundation exit is
complete. Ready ROCm, CUDA, SDK-hosted MCP/native attachment and capability lanes
now proceed independently through their existing owners. Live policy transitions
require their actual supported consumer; generalized continuation, profiling and
GPU recovery remain with the follow-on owners below.

### PS-F2 — Programmable contracts, records and observation

Contract: [typed authoring](API_AND_PROTOCOLS.md#4-programmable-authoring-and-live-control)
and [commands/results/observations](API_AND_PROTOCOLS.md#5-operations-errors-and-observation).

- [x] Establish serial-task drafts, scoped IDs, atomic bounded edits, validation,
  immutable freeze/derive and exact retained preparations over loaded models.
- [x] Extend the same boundary to distinct model/mapping drafts and their
  original semantic/provider contracts.
- [x] Qualify existing authenticated model definitions and actual CPU RMS
  closed-region preparation/execution through SDK and restricted adapters.
  Native source-template records retain VerifiedTensorSource and ForwardPlan;
  GGUF invocation records and general GPU region preparation remain unsupported.
- [x] Preserve canonical ModelProgram/ForwardPlan, complete ports/shapes/source/
  parameter/numerical/state/effect/observation contracts and original binding.
  The CPU provider supports one stateless OnePlus RMS region with its exact
  profile/gamma/epsilon; final ResidualRms and other operations refuse.
- [x] Expose owned serial-task operation/result schemas, capabilities and safe
  typed errors through restricted Client; borrowed native interfaces remain valid.
- [x] Establish service-wide adapter grants and native mutation/private-detail
  enforcement without introducing a general identity-management framework.
- [x] Expose bounded original node/port/operator inspection through SDK and
  adapters so agents can discover a region from an imported recording. Shared
  detailed pages preserve original semantics; learned tensor values remain separate.
- [x] Expose owned contracts and native grants for supported resource inspection,
  prepared-region estimates and checkpoint observations. Transport principal/
  endpoint identity is assigned to PS-M1/M2 below.
- [x] Atomically save/replay scoped portable-task recipe commands with bounded
  retention, immutable results and fresh-binding recovery.
- [x] Extend deduplication to supported CPU mapping preparation: retain resolved
  recipe and original operation before dispatch, immutable attempt outcomes,
  bounded inventory/replay and explicit new-key rerun. Distinguish durable facts
  from current live references; current grants apply to first submission/replay.
- [x] Persist portable task recipes and their command results before durable
  acknowledgement, reusing atomic publication without a separate index.
- [x] Persist supported original authenticated model/mapping recipes, with exact
  source/semantic/program compatibility before fresh native restore. Unsupported
  recordings require explicit later capability support, not a parallel graph IR.
- [x] Issue restart-random, JSON-safe Service reference namespaces for durable
  command intent; preserve existing typed native/wire references.
- [x] Reconcile CPU attempts without invented retirement: atomically interrupt
  unstarted work; preserve Started/CompletionUnknown until the original owner
  records an outcome. Never infer death from a different Service or restore credit.
- [x] Keep retained management terminals separate from bounded control delivery;
  expose exact gaps, per-Service cursors, original timestamps and operation IDs.
- [x] Expose original compact scheduler counters and bounded typed resource facts
  through Client and restricted adapters, without hot-path instrumentation.
- [x] Establish read-only [resource inspection](API_AND_PROTOCOLS.md#45-resource-policy-and-cache-control)
  over original limits/queue/counters and process-wide accounting, with bounded
  ledger pages and explicit sampled consistency.
- [x] Project original conservative prepared-region host output/scratch bounds
  through Resources and the adapter without reservation or a capacity guarantee.
  Saved defaults retain the existing settings transaction; live policy and dynamic
  memory work remain with the actual consumers listed below.
- [x] Establish checkpoint envelope/compatibility contracts using the existing
  committed GGUF CPU codec, with original-source inspection and advisory target
  compatibility. Distinguish records/rerun, numerical restore and full task resume.
- [x] Document existing recognized primitive/artifact/provider extension
  boundaries in the API contract; worker IPC remains with its PS-X consumer.
- [x] Complete native Client/adapter conformance, supported draft preparation,
  idempotent recovery and truthful unsupported-capability acceptance.

### Conditional follow-ons — original owners, still open

These do not broaden F2's supported CPU/native claim. Add each contract with its
actual consumer and preserve unknown/unavailable results until then.

| Open work | Existing owning phase |
| --- | --- |
| Transport/principal identity, endpoint authentication and cross-build metadata | PS-M1/M2, API §6; native restricted grants already apply. |
| Additional durable effects | Each capability owns its actual effect. Task activation publication/reconciliation and keyed CPU preparation are implemented in the shared command store. |
| Physical-domain epochs and submitted GPU recovery | First real backend/device-dispatch consumer; PS-X adds child admission/supervision. Unknown work stays fenced until original trusted retirement proof. |
| Execution/profile provenance, trace budgets and separately authorized raw capture | PS-E1; bounded native management observation is already available. |
| Live policy generations, lower-cap drain and old obligations | First supported memory/policy consumer, including PS-E2; preserve spendable admitted guarantees/progress credit. Current resource limits are immutable; no empty policy framework or foundation gate. |
| Elastic demand, dynamic allocation, paging and tier maintenance | Existing memory/serving/backend plans; unknown demand is unavailable, not zero. |
| Worker IPC, artifact ABI and isolation | PS-X with the first resource-consuming child; parent-issued authority and actual retirement remain required. |

### PS-F3 — Live ownership and common foundation exit

Contract: [references and activation](API_AND_PROTOCOLS.md#4-programmable-authoring-and-live-control).

- [x] Implement bounded live add-registration for compatible CPU host-text loads
  through original catalog/admission; loading B preserves registered A, its
  source owner and existing sessions.
- [x] Atomically publish exact new registrations only after preparation;
  failed unpublished work retires through original owners.
- [x] Add generation-guarded serial-task binding activation for an existing
  qualified preparation and exact binding retirement.
- [x] Retain all original owners for an admitted serial composition/session,
  including later-stage models; admit compute workspace at actual stage boundaries.
- [x] Account old/new coexistence for supported host-text additions, fail
  preparation without damaging active service, and expose explicit drain/reprepare
  when coexistence/configuration cannot fit.
- [x] Preserve original admitted model/source/buffer/queued-work lifetimes and
  StateRoot publication on accepted consumers. Existing physical capture/cache/
  quarantine boundaries remain authoritative; new backend behavior stays conditional.
- [x] Persist activation intent separately from observed generation; reconcile
  crashes/retries without duplicate publication or invented device completion.
- [x] Reuse accepted committed CPU checkpoint compatibility/restore and original
  StateRoot/charge retirement. General migration/full task resume stays in PS-S.
- [x] Complete load A → run A → load B → direct/serial task → serve, guarded
  retained-stage change, conflicts/refusals and rerun. Reuse accepted source-bound
  CPU region inspection, actual pressure refusal and fresh-binding recovery.
- [x] Accept the assembled foundation on its verified scope and unblock ready
  parallel lanes immediately; no full MCP or performance parity gate.

### Parallel backend lanes — existing owners

- [ ] Resume retained ROCm P3C work after the foundation exit through
  [CPU/GPU optimization](../cpu-gpu-optimization/TODO.md) and
  [model execution](../model-execution/TODO.md); preserve original evidence.
- [ ] Run CUDA correctness/parity independently after the same exit through
  those existing backend owners and [serving](../serving-and-speculation/TODO.md).
- [ ] Coordinate shared source/build/device capacity; neither backend's result
  nor MCP completion is a prerequisite for the other backend's work.

Memory/serving work follows the [shared dependency split](../memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md#7-delivery-and-acceptance):
one common accounting/pool/scheduler owner, independent HIP/CUDA direct
consumers, then integrated elasticity on each ready backend. Basic bounded
scheduling does not depend on PS-E; live parking needs its PS-S continuation
scope. Concrete implementation items stay in the owning memory/serving TODOs.

These are scheduling/integration items, not duplicate backend acceptance lists.
Vulkan and optional compiled providers keep the later priority in the full plan.

### PS-M — SDK-hosted MCP and native attachment

Contract: [MCP projection](API_AND_PROTOCOLS.md#7-mcp-projection-m1)
and [native attachment](API_AND_PROTOCOLS.md#6-native-attachment-protocol-m2).
Use optional rmcp and existing HTTP/async/serde libraries; no custom framing or
CLI-private SDK. M1/M2 remain independent over the native foundation.

- [x] M1: implement optional stdio/byte-stream MCP host directly over Client,
  usable by embedded SDK applications without CLI/daemon dependency.
- [x] M1: expose current restricted native capabilities, task/model/mapping
  authoring and inspection, task activation/durability, resource observations,
  operation get/cancel/results and bounded control pages with original grants.
- [x] M1: extend the owned native adapter to existing-byte model load/unload,
  bounded model inventory, source discovery/configuration, settings, loopback
  listeners, cache maintenance and bounded Service-owned inference through MCP.
  Fixed grants and original owners remain authoritative; acceptance is recorded
  in the completed operational MCP section above.
- [x] M1: project explicit acquisition preview/pull for bounded HF/GitHub file
  selections and compiled exact catalog recipes; preserve consent, payload holds,
  pinned source/cache identity and native retained operations. No download follows
  from model load or discovery. Acceptance is recorded in the acquisition section.
- [x] Project explicit GGUF filename-tag acquisition through SDK/MCP and attached
  TUI/Web. Preserve native resolution, pin, bounded closure and explicit consent.
- [ ] Project filter/release selections when an actual consumer needs them;
  these remain native-only. Live policy and missing memory/tier capabilities
  retain their actual consumers.
- [x] M1: add authorized MCP resource discovery/read over existing native queries,
  exact Service/reference identities, original grants/redaction and bounded retained
  outcomes. Resource links preserve accepted operation identity across reconnects.
- [x] M1: project bounded native control-ring invalidations through current-core
  subscriptions; immutable observe, exact Service URI, independent cursors/gaps,
  bounded filters/output and joined listener lifetime retain original owners.
- [ ] Project other resource invalidations when their actual consumers require
  them; extend original owner publication coverage before promising full changes.
- [x] M1: add authenticated private loopback HTTP hosting with an explicit endpoint
  bearer, immutable native grants, current JSON/SSE protocol and bounded joined
  lifetimes. Stdio retains its host-process credential policy.
- [ ] Add public OAuth interoperability and remote TLS when an actual deployment
  consumes them; the preconfigured private host does not claim that authorization
  contract or native M2 attachment.
- [x] M1: advertise the current supported 2026-07-28 core through rmcp; native
  operation polling needs no optional Tasks/Events. Add extensions only with an
  actual consumer; no legacy compatibility is advertised by this host.
- [x] M2 initial control transport: authenticated private Unix HTTP/JSON endpoint,
  fixed native grants, original live service identity and bounded query/command
  projection. `Connection` accepts typed native inputs and returns canonical owned
  JSON values. Retain native operations across reconnect and host shutdown.
- [x] Separate pure `DownloadStatus`/observation and model/region inspection DTOs
  from acquisition/cache execution gates. Keep original native publication and
  provider methods capability-bound; minimal-build decode fixtures qualify metadata.
- [x] M2: bounded native SSE over the original observation ring, with exact pages,
  explicit cursor/gap handoff, bounded frames/heartbeats/shared admission and joined
  host ownership. Caller-owned `ObservationStream` supports cancelled reads and
  explicit reconnect without resubmitting or cancelling accepted operations.
- [x] M2 owned control SDK: `ControlClient` dispatches typed queries/commands,
  capabilities, operations/cancellation and observation pages over direct adapters
  or authenticated attachment. Pin grants, preserve native errors and distinguish
  transport uncertainty; no new Runtime, store or mutation retry.
- [x] Integrate owned M1/M2 control: the same MCP stdio/private HTTP host accepts
  `ControlClient`, intersects remote support and joins complete async handlers and
  subscriptions while accepted work retains original Service ownership.
- [x] Decode typed region, preparation, checkpoint and authoring metadata across
  builds; preserve exact references, native grants and unsupported-host refusal.
- [x] M2 owned foreground streams: `ControlClient::run` uses the original receipt,
  exact initial request identity and complete native terminal over direct/attached
  SSE, with fixed output grants, bounded framing and cancellation on owner loss.
- [x] M2 owned SDK model handles: connect explicitly or to the default host,
  inspect an exact `ModelReference`, stream/await original foreground output;
  borrowed direct owners stay direct.
- [x] M2 collected foreground `.start()` and drainable cancellation on the original
  Service collector. A cancellation acknowledgement is not a terminal result.
- [ ] M2 artifact transport for actual client-local data consumers.
- [x] M2 control process modes: foreground daemon and MCP stdio with serialized
  attach-or-embed; auth/version/busy/live-owner errors cannot trigger another Runtime.
  Reserve the original endpoint before Service construction and retain its lock
  through failed startup, native transport failure and joined owner cleanup.
- [x] Preserve explicit embedded/connect modes and fixed host-relative native
  configuration/grants in the owned control process consumer.
- [x] Explicit Web attachment over the existing owned client, browser presentation
  and action slot: live loaded-owner observations, foreground invocation, exact
  unload and fixed-host allowlisted settings. Preserve native grants, original
  receipt cancellation, host-relative configuration and observer-only UI cleanup.
- [x] Add fixed-host configured/cached-selector load and load-and-run to attached
  Web, retaining one supervised Load operation, original policy and exact refs.
- [x] Add bounded portable host cache/device inventories and attached Models/Devices
  reads, with exact cached selection/load and original cold owner invalidations.
- [x] Project existing cache inspect/verify/alias/reclamation through attached Web,
  with portable requests, exact typed outcomes, explicit confirmation, original
  reader/reference checks and bounded retained ownership across reconnect.
- [x] Add bounded fixed-host source/catalog inventory and attached local/curated/
  explicitly online BrowseSources, retaining original grants, private-path filtering,
  exact page intent, native operations and reconnect ownership.
- [x] Add attached source management over original ReadSources/ReplaceSources,
  with pinned observations, hidden local-root preservation, exact document
  conflicts, safe retained outcomes and explicit staged browser saves.
- [x] Add portable original repository inspection and attached read-only file
  observations, with exact provider/pin/size facts, payload holds, bounded native
  retention, private-error filtering and explicit metadata-only intent.
- [x] Add portable original partial checkpoint inventory and attached read-only
  Transfers, preserving whole-scan bounds/failures, duplicate positions, exact
  sizes, independent cursors, cold invalidations and original active owners.
- [x] Add portable named profile inventory and attached lifecycle over original
  Settings, with trusted namespace authority, exact retained observations, safe
  inactive editing, protected host/default and original reconnect ownership.
- [x] Let an attached user select a stored named profile for one future foreground
  prompt on an exact ready registration. Revalidate its original Settings read;
  do not activate a profile or redirect an admitted owner.
- [x] Add portable original listener requests and attached inspect/start/stop,
  preserving exact ready model scope, full listener references, fixed grants,
  loopback defaults, retained operation ownership and independent observer cleanup.
- [x] Add explicit attached acquisition preview/pull with original native consent,
  immutable selection, fixed cache policy, payload holds and retained ownership.
- [x] Project attached live transfer observation and pause/resume/cancel through
  the original single download owner, exact Service/download references, independent
  fixed authority and acknowledged native pause boundaries. Cold partial records
  and retained acquisition operations keep their separate identities.
- [x] Add serialized TUI/Web attach-or-embed through existing daemon/MCP endpoint
  ownership: reserve before Service construction, embed only on verified absence,
  preserve explicit embedded/connect modes and fixed grants/policy, join cleanup.
- [x] Expose Serve Start/Stop directly on the pane. Real embedded Qwen CPU PTY:
  mouse Start left listener idle in its address form, accepted `127.0.0.1:0`,
  then `/v1/models` returned 200. Stop kept that endpoint live until exact
  confirmation; afterward TCP refused connections and registration 1 stayed
  Ready. Compact and wide hit targets, attached grants and stale controls passed.
- [x] Attach TUI Home/Running/Serve to original portable observations and exact
  loaded-model/listener actions. Reuse Actions/ControlClient and foreground receipts;
  restore the terminal before joined observer cleanup, with no local config reads,
  replacement-Service adoption or automatic mutation replay.
- [x] Add bounded attached TUI Models/Devices observations, configured/cached
  load and original cache maintenance through the accepted Web/native owners.
- [x] Browse fixed-host sources and bounded repository/file metadata in attached
  TUI Discover. Share the native/Web operation owners; local rows never load.
- [x] Edit sources from attached TUI Discover against the retained host read;
  preserve hidden roots, stale-document refusal and explicit draft lifetime.
- [x] Page read-only host checkpoints in attached TUI Transfers. Observe the exact
  live transfer separately in Downloads; control only with the independent grant.
- [x] Preview and explicitly acquire pinned selections in attached TUI using the
  original Web/native operation, with no transfer on draft edits or navigation.
- [x] Page and manage named profiles in the attached TUI through the original
  Settings operations. Absent grants/namespace stay unavailable; profile
  activation and per-request execution overrides are not implied.
- [ ] Add explicit upload/import when an actual client-local data consumer needs
  that boundary.
- [x] Qualify M1/M2 metadata equivalence on an independently built backend-free
  reader against the original rich host’s direct native results.
- [ ] Keep public inference, browser-safe control and privileged experiments
  separate under the common native authorization rules.

### PS-C — task and model composition

- [ ] C1: simple chain plus bounded typed acyclic task graph; terminal text
  fan-out/join/format and final streaming over original admitted model calls.
- [ ] C1: typed edge identities/capacities/backpressure/context checks, independent
  stage sessions, legal cancellation and staged publication.
- [ ] C2: source-bound authored model with recognized primitives/reusable regions,
  actual parameter roles/numerics/state and one generic catalog/load adapter.
- [ ] C2: generalize canonical values/outputs/state only for the concrete authored
  model; no second graph interpreter or canonical executable IR.
- [ ] C2: validate intended model against independent specification/reference,
  then candidate lowering and all affected state against accepted semantics.
- [ ] Joint exit: authored model in a useful task graph, through SDK first and
  MCP projection when available; C1 and C2 can progress independently.

### PS-K — execution mapping and transforms

- [ ] K1: extend requested/prepared/executed many-to-many provenance with actual
  artifacts, placements, lifetimes, dependencies, bridges and unavailable detail.
- [ ] K1: explicit typed resident kernel chains/layout/capture recipes through
  original providers and prepared ownership.
- [ ] K2: execute one supported replacement covering at least two canonical
  semantic operations, preserving all escaping values/state/observations.
- [ ] K2: preserve finite-precision rules, post-mapping physical liveness and
  qualified cancellation boundaries; compare the connected plan.
- [ ] Distinguish source operations/submissions/dispatches, logical/measured bytes
  and fused-region timing; never invent missing internal measurements.
- [ ] Save/rerun actual mappings. Unsupported requests stay explicit; a slower
  correct primitive can remain reusable without production selection.
- [ ] Work on existing models immediately; new-definition mapping waits only
  for its particular C2 model, not generic task graph/MCP/parity completion.

### PS-E — profiles, experiments and policies

- [ ] E1: record supported workload observations with exact/sampled/aggregate/
  unavailable provenance; metadata profiles are not exact replay inputs.
- [ ] E1: authorized replay or declared synthetic workloads, full offered-work
  outcomes, correctness/state, latency/goodput/fairness and resource costs.
- [ ] E1: bound trials, compilation, time, retained artifacts/traces, workspace,
  concurrent trials and live-serving interference.
- [ ] E1: persist recipes/attempts/results/lineage and truthful no-gain outcomes;
  initial comparisons use existing qualified variants.
- [ ] E2: finite prepared policies with actual phase/cohort/shape/layout/state/
  target/resource guards; common allowed variants for cohort members.
- [ ] E2: pin session policy membership; qualify transitions and pre-submit
  baseline fallback while retaining submitted failure/retirement behavior.
- [ ] E2: reuse F3 activation/coexistence and account retained code/captures/
  parameters plus peak concurrently live scratch/state.
- [ ] E2: actual guarded selection, capacity/no-match, old sessions, generation
  conflict and bounded observation on a declared trial route; no speedup required.
- [ ] Keep production policy unchanged without qualified gain. Add background
  bounded retuning with hysteresis only as a consumer of this same loop.

### PS-S — qualified continuation

- [ ] Extend qualified neural checkpoints with task/RNG/input/output/session
  frontiers and explicit source/backend/layout compatibility.
- [ ] Implement supported continue/resume/rerun/fork using original state and
  durable command recovery; preserve emitted versus consumed output.
- [ ] Qualify a real single-model stop/restart/continue first; add concrete
  pipeline stage/edge continuation when C1/C2 contracts support it.
- [ ] Add state migration only for actual useful qualified pairs; no universal
  restoration claim from saved recipes or metadata.

### PS-X — isolated extension

- [ ] Isolate bounded compilation/artifact intake and a real native trial.
- [ ] Implement parent-issued resource envelopes, actual IPC admission/supervision/
  completion/retirement with the first resource-consuming child.
- [ ] Preserve unavailable/quarantined domains on unknown completion; child
  process_shared and process death cannot mint/release global resource credit.
- [ ] Qualify an honest dedicated/maintenance GPU scope first where needed;
  shared-device and GPU-fault containment claims require their own acceptance.
- [ ] Execute a newly supplied known-contract implementation, record checks and
  benchmark results, and preserve its isolation during ordinary preparation.
- [ ] Separate numerical/performance qualification from trusted in-process
  promotion or live activation; enforce the explicit trust boundary.
- [ ] Extend missing semantics/providers by controlled normal build/host
  replacement unless a real supported extension ABI exists.
~~~~~

#### serving-and-speculation

[.agents/plans/serving-and-speculation/TODO.md](../plans/serving-and-speculation/TODO.md) — read the full current TODO, including committed groups, qualification and tests.

~~~~~text
## Uncommitted

### Elastic context / direct paged execution — 28 Nov

[Shared memory contract](../memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)
extends the existing [paged-state design](BATCHING_AND_PAGED_STATE.md).
Follow PS-F1 → F2 → F3, then one common accounting/pool/scheduler
integration owner. HIP/X2 and CUDA/L5 consumers qualify independently;
integrated elasticity needs the common core plus its ready backend,
not all backends or MCP. Optional tiering follows the resident path.

- [ ] Integrate qualified direct page-table append/attention and mixed
  recurrent/conv domains through existing forward/StateRoot owners.
  Bound tile/append scratch; no full-context gather on the selected direct
  path. Retain the accepted CUDA gather/contiguous baseline; Vulkan later.
- [ ] Separate bounded queued-request, retained session/state and active
  operation admission. Reuse original parent-scoped quotas and credit/backing
  conversion without double charging. Executor demand quotes exact incremental
  page/COW/vector/table and transient peak needs for the actual phase/chunk/
  cohort; original admission supplies the permit before enqueue.
- [ ] Extend existing ready selection with bounded compatible cohorts,
  fit-aware prefill chunks/width, decode service gaps and aging of prefill
  and capacity deferrals. Preserve dependency/output backpressure; waiting
  rows retain state but no unrelated scratch. Requested priority/QoS remains
  within grants, hard capacity and guarantee isolation.
- [ ] Enforce progress beyond a one-step margin: retain completion/retirement
  capacity plus a selected bounded completion envelope or qualified reclaim/
  park/recompute or explicit elastic-exhaustion path. Stop growth/admission
  when none can progress; resolve the permitted victim observably and return
  capacity only after actual retirement. Never consume another guarantee,
  silently truncate/reset state or reclaim unknown work.
- [ ] Coordinate batch page/slot checkout and idle trim with memory owner.
  Cache eviction/idle return is not physical reclaim; expose pending/retired/
  quarantined backing and original credit return. Shared source/state owners,
  weights, captures and transfers compete under the same physical parent.
- [ ] Expose per-request/effective policy, wait reasons and actual accounting
  through common Service/SDK/MCP observations, with local native scheduling.
  Qualify Auto and useful concurrency using existing short/long/ragged/prefix,
  refill, slow-client and pressure scenarios: TTFT/ITL, goodput, actual peak/
  idle memory, copy/dispatch, fairness and source/state/cancellation/retirement.
  Validate the coherent batch; no per-helper acceptance cycle or new ledger.
- [ ] Tier-aware asynchronous IO with bounded queued bytes/concurrency:
  admit source/destination/staging overlap; restore before cohort entry.
  Deduplicate compatible fetches and preserve independent cancellation.
  Protect decode/guarantees and publish
  verified destination state before releasing its source. Prefix miss can
  recompute; safe live parking needs applicable complete continuation support.
  Compare enabled tier policies under existing mixed concurrent scenarios.
  Follow the [tiered cache contract](../memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md#5-tiered-state-cache-and-configurable-storage-providers);
  no synchronous storage read in resident decode or unqualified context claim.

### OA-1 — async serving transport (26 Nov; after UX-P)

- [x] OA-1A: mature bounded text HTTP/1 substrate over original service,
  admission and event owners. Focused serving 25/0/0 and engine 110/0/0,
  strict lint; actual cached CPU CLI/native/Firefox listener lifecycle with
  model list and both alias completions on one persistent TCP connection
  passed (55.52s). Real SDK listener/owner lifecycle passed (8.83s).
  Assembled offline private-network gate passed (819.3s), 2,538/0/109 across
  318 Rust suites, release TUI/Web, installer and scripts.
  No numerical/GPU performance comparison. See the
  [OA-1 design](NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-1--async-transport-substrate).
- [x] OA-1B primitives: shared decoded-body reader with charged fixed/unknown
  backing, absolute deadline, cap and trailer refusal; current fixed-length
  text path migrated. Actual private TCP chunked fixture verifies growth,
  empty/exact/overflow/deadline and full charge retirement. Cached
  tokio-tungstenite 0.29.0 owned upgrade path over the original connection
  and wire budget, bounded frames/reassembly/direct message IO, auth and
  adapter admission before switching. Actual internal test-adapter sockets
  verify authorization, invalid handshakes, frame/message and wire budgets,
  slot retention, ping/pong, close, disconnect, stop and ledger retirement.
  No public Realtime capability or modality route. Focused strict lint and
  serving 31/0/0 passed. Actual cached CPU CLI/native/Firefox lifecycle
  1/0/0 (60.72s) and SDK listener/model lifecycle 1/0/0 (10.33s).
  Full isolated workspace gate passed (466.3s): 2,544/0/109 across
  318 Rust suites, release TUI/Web, installer and scripts.
- [x] OA-1B public chunked text: pinned cached Hyper 1.13.0 server-parser
  patch refuses mixed TE/CL and repeated CL before normalization; exact
  upstream bytes except role.rs and local patch notice. Same charged
  reader, authorization, JSON/SSE, persistent connection and listener.
  Actual public socket tests verify exact cap, UTF-8 split, complete-body
  admission, pipeline, bad framing, unauthorized/oversize/trailer refusal
  and partial disconnect charge retirement. Focused serving 33/0/0 and
  strict lint pass; real cached CLI/TUI/Web (60.52s) and SDK (9.11s)
  regressions pass 1/0/0 each. Assembled HIP/Vulkan/CUDA compile
  boundaries, full-default/CPU strict lint, GPU boundary tests 26/0/2,
  source-only regressions and dependency isolation passed. Initial gate
  timed out at 1100s compiling CPU workspace tests. Full isolated retry
  on 08a9d30e exited 0: 2,546/0/109 across 318 Rust suites, release TUI/Web,
  installer and scripts. Nix source filter/check updated and syntax passes;
  exact locked source-integrity derivation blocked by four unavailable
  flake source hashes offline. No new physical GPU qualification.
- [x] OA-1B multipart: acquired only pinned multer 3.1.0 with index
  checksum verification; other dependencies cached. Vendor strict initial/
  final delimiter, decoded EOF and duplicate part header policy in its
  existing state machine. Reuse original bounded reader, shared charged
  backing, aggregate/per-part/count and metadata bounds, absolute deadline
  and cancellation ownership. Private real socket tests verify complete
  forms and rollback including real host-budget refusal; ordinary server
  refuses media and non-JSON text input. Focused 38/0/0, strict lint,
  architecture passed. Real cached CLI/TUI/Web and SDK passed (76.57s
  and 14.07s). Full isolated gate exited 0 (902.1s): 2,551/0/109 across
  318 Rust suites, release TUI/Web, installer and scripts. Exact Nix
  source-integrity remains separately unverified. No second parser, media
  capability or new scheduler. OA-1 accepted.
- [x] OA-2: core typed text intent and engine SemanticRequest retained
  by original queue/worker; legacy single text and SDK/CLI converge.
  HTTP no longer frames Qwen prompts. Model-owned validation, exact
  rendered byte and prompt/scratch bounds, shared Qwen renderer, original
  typed ResponseEvent/receipt. Preserve configured rendered chat cap;
  typed single-user chat also rejects role delimiters; raw unchanged.
  Legacy-only service/tokenizer adapters refuse structured chat rather
  than flatten. Focused engine/serving 163/0/0 and strict lint, tokenizer
  suite 7/0/0 and actual cached approved-tokenizer test 1/0/0 passed.
  Actual cached CLI/TUI/Web and SDK regressions passed (67.77s and
  15.85s); full isolated assembled gate 2,553/0/109 across 318 Rust
  suites (878.6s), release TUI/Web, installer and scripts passed.
  No Responses, arbitrary Jinja, new modality, model owner or scheduler.
- [x] OA-3: Models list/retrieve accepting aliases, stateless Responses
  text create/stream directly on SemanticRequest and original receipt.
  Typed text items/instructions, bounded metadata/greedy controls,
  charged bounded projection and exact restored prefix usage. Canonical
  ordered SSE completed/incomplete/failed, server request/response/item
  IDs, named parameter refusals; preserve legacy metrics stream ID.
  Focused 167/0/0 and strict lint passed. Cached official OpenAI SDK
  2.33.0 strict actual Qwen3.5 Models/Responses JSON/SSE and Chat parity
  passed; real native/browser/official SDK (80.88s), Rust SDK (15.02s)
  and full isolated gate 2,557/0/109 (318 suites, 617.5s), release
  TUI/Web, installer and scripts passed. Store defaults false locally;
  explicit persistence/continuation, tools, non-text and unsupported
  controls refuse. OA-3 accepted.
- [x] OA-4A: foreground store/retrieve/delete/input-items pagination and
  previous_response_id. Listener-local memory-only charged quota 64
  pending/retained slots, 32 MiB conservative reservation, 30min expiry
  and final-reader credit retirement. Normalized text history excludes
  prior instructions; actual assistant output replay, no parent chain
  or model-state retention. Foreground cancellation explicitly refused;
  disconnect cancels original receipt. Focused 170/0/0 and strict lint
  passed. Real installed SDK 2.33.0/CLI/TUI/Web (134.83s) and Rust SDK
  (15.18s) passed, including exact Chat parity and deletion. Full
  isolated gate 2,560/0/109 (318 suites, 690.5s), release TUI/Web,
  installer and scripts passed. OA-4A accepted.
- [x] OA-4B: bounded joined nonstream background response execution,
  independent of create connection, polling and explicit original receipt
  cancellation, terminal race/idempotence, safe failure fallback and
  joined shutdown. Same quota and final reader ownership, hard 64 task
  handles. store=true 30min continuation, background store=false 10min
  temporary polling only; foreground unchanged. Default/soonest window.
  Background stream/replay refused. Focused 172/0/0, strict lint passed;
  real installed SDK/CLI/TUI/Web (130.88s, actual cancelled) and Rust
  SDK (14.36s) passed. Full isolated gate 2,562/0/109 (318 suites,
  377.3s), release TUI/Web, installer and scripts passed. OA-4B accepted.
- [x] OA-4C: conversation/item resources and atomic context append.
  Same protocol quota and original semantic admission; exact item IDs,
  bounded pages, exclusive mutation lease, terminal append/cancel race
  and independent stored response snapshots. Focused 177/0/0 and strict
  lint passed. Real official SDK 2.33.0 and cached CLI/TUI/Web lifecycle
  passed (124.91s) after serial retry; Rust SDK passed (15.56s). Full
  private-network assembled gate 2,567/0/109 (318 suites, 342s), release
  TUI/Web, installer and scripts passed. OA-4C accepted. See design and
  current handoff for local bounds, retention and retry details.
- [x] OA-4D: exact input-token counting through the original charged
  selected-model tokenizer and shared semantic/rendered input bounds.
  Read-only committed conversation snapshots, previous-response replay,
  original registry reader, no generation queue ticket/session/output/
  prefix or metrics. Native Runtime and official Responses count endpoint.
  Focused 179/0/0 and strict lint passed; real cached Qwen3.5 official
  SDK 2.33.0/CLI/TUI/Firefox (162.61s), Rust SDK (18.79s) passed.
  Full private-network gate 2,569/0/109 across 318 suites (783s),
  release TUI/Web, installer and scripts passed. OA-4D accepted.
- [x] OA-4E implementation: bounded background streaming/replay and
  resumption over the existing joined job/receipt, shared typed SSE
  projection and charged immutable replay, exclusive sequence cursor,
  atomic terminal/context publication. Focused 182/0/0, strict lint,
  actual installed OpenAI SDK 2.33.0 stream/resume/cancel and Rust SDK
  lifecycle (19.96s) passed. No duplicate scheduler/model state.
  Full assembled private-network gate 2,572/0/109 (318 suites, 548s)
  passed, including release TUI/Web, installer and scripts.
- [x] OA-4E final acceptance: serial real resident Firefox/CLI/TUI
  lifecycle revalidation passed (83.29s) on unchanged 37723346.
  Earlier Firefox model-load timeout did not recur; no weakened
  admission or timeout. OA-4 accepted.
- [x] OA-5 text compatibility implementation: typed Chat text parts,
  neutral controls, route-specific validation and named refusals;
  preserve original raw legacy request and token metrics. Shared
  checked usage and finish reason, exact cached/total JSON/SSE counts.
  Focused 184/0/0 and strict lint passed.
- [x] OA-5 acceptance: actual cached official SDK 2.33.0/CLI/TUI/
  Firefox (184.78s) and native Rust SDK (13.99s) passed. Full isolated
  gate 2,574/0/109 (318 suites, 306s), release TUI/Web, installer and
  scripts passed. Earlier admission and fixture-only SDK construction
  failures resolved without production changes; see live handoff.
  Capability-bound tools/structured output/media/non-greedy sampling
  remain explicit unsupported until real implementations are qualified.
- [x] OA-6A: native BERT sentence encoder candidate and shared CPU
  noncausal math; verified single-file Safetensors owner, I64 index
  storage (never a floating projection), original WordPiece source
  semantics, bounded admission and result lifetime. Independent
  synthetic source/vector and ownership tests pass (489/0/16 focused);
  default CLI compile passes. Earlier interrupted assembled gate
  1,844/0/95 (255 suites) retained as history.
- [x] Full isolated gate on unchanged OA-6A 6a5e3518: 2,581/0/109
  (319 suites, 580s), acquisition/release/installer checks passed.
- [x] OA-6B implementation: native embedding request/ordered charged
  vector batch and generic existing receipt, one registry/FIFO/worker
  pool with shared active slots and original retirement. Actual verified
  synthetic BERT SDK plus mixed scheduling, cancellation, accounting
  and loopback refusal pass. Focused 246/0/1 (26 suites), strict lint.
  Explicit candidate feature; no trained-model or public eligibility.
- [x] OA-6B full workspace acceptance: 2,584/0/109 (321 Rust suites, 834s), complete isolated gate passed.
- [x] OA-6C wire implementation: original registry public-capability
  gate (default false), original typed receipt, strict four input forms,
  fixed-width controls, float/LE-F32 base64 and exact usage; bounded
  projection, cancellation, catalog and changed-width admission refusal.
  Actual source-bound synthetic BERT/installed OpenAI SDK 2.33.0 pass,
  focused 246/0/1 (26 suites), strict lint. Candidate remains native-only.
- [x] OA-6C workspace gate: 2,585/0/109 (322 Rust suites, 575s), complete isolated gate passed.
- [ ] OA-6 final trained-model acceptance: authorize/acquire only pinned
  MiniLM-L6-v2 original Safetensors (~90.9 MB) and exact config/tokenizer/
  vocab/module closure, qualify actual learned vectors and tokenizer IDs
  against independent reference and real memory/cancellation. Bind
  qualified built-in loader/public eligibility and rerun actual SDK.
  No fabricated embedding or separate execution owner. OA-6 remains open.
- [x] OA-7A: cached original Gemma4 E2B native audio frontend, complete
  12-layer learned USM encoder and language projection (F32 reference,
  BF16 coefficients), reusable CPU FFT/conv and original source/credit.
  Actual independent Transformers/PyTorch parity: 4/16 x1536 rows,
  max abs 2.5749e-5/4.3988e-5, relL2 1.039e-6/1.594e-6; log-mel
  max abs 4.77e-7, cancellation and ownership pass (28.20s). Focused
  125/0/13, strict lint. No download, ASR or public audio eligibility.
- [x] OA-7A assembled workspace gate: 2,587/0/110 (322 Rust suites, 570s), complete isolated gate passed.
- [x] OA-7B: one original authenticated window source for audio/language,
  bounded original scalar/conv parameters, same family traversal/StateRoot
  audio prefill and cached decode. Exact PAD lookup + audio PLE projection.
  Actual independent 524288 logits max abs0.000320435/0.000189781,
  relL2 0.000004470/0.000009288, exact argmax. Combined retained
  74,392,844 bytes, existing two learned audio cases and cancellation/
  result retirement passed. Focused222/0/14 strict lint; no ASR claim.
- [x] OA-7B assembled workspace gate: 2,591/0/111 (322 Rust suites, 679s), complete isolated gate passed.
- [x] OA-7C implementation: original source-bound audio prompt/tokenizer,
  native typed transcript/usage/finish and cooperative finite speech
  steps in original Runtime/registry/FIFO/worker/receipt; mixed task
  admission, cancellation and joined retirement. Actual local synthesized
  speech independent reference "Hello world"; native prompt exact match.
  Focused247/0/2, strict lint. No new download or public eligibility.
- [x] OA-7C native learned consumer: actual native SDK "Hello world", input=41, output=3 including stop, finish=Stop; 263.484s completion, full real test passed 292.62s (including cancellation/retirement).
- [x] OA-7C assembled workspace gate: 2,593/0/112 (324 Rust suites, 617s), complete isolated gate passed.
- [x] OA-7D implementation: original public registration/limits gate,
  authenticated bounded multipart fixed/chunked PCM16 mono16k WAV,
  JSON truthful token usage/plain text and explicit unsupported controls,
  length/output refusal, original receipt/deadline/cancellation.
  Focused249/0/3, strict lint, actual TCP control tests. Candidate remains
  native-only; explicit test-only learned adapter for wire qualification.
- [x] OA-7D actual learned installed SDK: actual installed OpenAI SDK2.33.0 strict JSON "Hello world", input41/output3/total44, exact independent reference; 264.264s SDK completion, real learned wire test passed292.73s including retirement.
- [x] OA-7D assembled workspace gate: 2,595/0/112 (324 Rust suites, 904s), complete isolated gate passed.
- [x] OA-7E implementation: explicit AST task in original SpeechJob/
  registry/receipt, distinct native/public capability and usage counters,
  task-bound admission, actual model-owned bilingual prompt and strict
  English target projection. Shared multipart PCM16 mono16k WAV
  /v1/audio/translations, JSON {text}/text, length422 and cancellation.
  Independent original F32 synthesized Spanish "Hola mundo" ->
  "Hello world",56 prompt/8 output IDs. Focused314/0/6 strict lint.
- [x] OA-7E actual learned installed SDK: actual installed OpenAI SDK2.33.0 strict JSON {"text":"Hello world"}, exact independent English target and native input56/output8 usage; SDK completion378.481s, real learned test passed399.51s including retirement.
- [x] OA-7E assembled workspace gate: 2,596/0/112 (324 Rust suites, 698s), complete isolated gate passed.
- [ ] Remaining OA-7: natural speech/general quality qualification before
  built-in production model promotion; synthesis/streaming only actual
  supported capability, no new model acquisition without authorization.
  No second source/runtime or fake text.

### OA-9 — Realtime and remaining modalities

- [x] OA-7E generated malformed bilingual terminal classification:
  inference-state failure, explicit length still incomplete.
- [ ] OA-8 actual generation/edit/variation: no eligible approved learned
  generator found in visible existing source inventory. No acquisition.
- [x] OA-9A text Realtime implementation: original authenticated
  WebSocket transport, explicit captured registration eligibility
  (ordinary CPU Qwen only), per-turn recheck, original semantic Runtime
  and receipt; bounded session history/controls, exact usage, deltas,
  stop/length/failure/cancel, stale refusal and joined retirement.
  Controlled real sockets and focused62/0/0 strict lint.
- [x] OA-9A actual installed SDK2.33.0/websockets16.0, cached Qwen0.8B
  GGUF, strict event schema and exact two-turn native text/usage/finish
  parity (19/8/27,27/8/35 both incomplete), actual retirement22.59s.
- [x] OA-9A final assembled workspace gate: 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed.
- [ ] Remaining OA-9: additional actual qualified modes only; no implicit
  streaming ASR/voice from finite speech, no audio/tool/VAD simulation
  or WebRTC claim. Then OA-10 applicable endpoint matrix/SDK/lifecycle
  closeout with explicit missing capability rows.

### OA-10 — Supported-capability compatibility closeout

- [x] Correct stale protocol-family markers; cold adapter availability is
  not loaded-model eligibility. Update serve help and publish one concise
  actual matrix at ../../../docs/OPENAI.md.
- [x] Public error/standard wire audit: accurate content-type message,
  Realtime safe operational observer, no diagnostic extensions in normal
  objects, explicit unavailable media/cloud refusal before inference,
  server-generated IDs and joined retirement. Focused63/0/0 strict lint.
- [x] Official SDK standard-object audit and changed real consumers:
  passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s).
- [x] Final assembled workspace gate: 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
- [ ] Independent qualified model/media expansion remains in owning
  queues; do not block ordinary supported text serving benchmarks on
  unauthorized acquisition or unimplemented capabilities.

### P3A — canonical original-source serving readiness — 27 Nov

- [x] Cold shared automatic/explicit physical cohort policy, optional
  exact original ROCm device envelope and existing UI/config surface.
  Preserve source numerical default and legacy flags; actual source
  admission and SDK scheduler remain authoritative.
- [x] Require complete input/output/total usage for comparable matched
  result, preserve distinct wire/provider clocks and independent
  numerical/source requirements.
- [x] Actual current physical ordinary ROCm route and complete
  workspace gate at 50f6e276: 2,603/0/112, 326 suites, 519s.
  All tested 0.8B/2B C1/C8 and 27B C1 native cells exact IDs/usage,
  actual cohort and envelope, explicit sequential control and
  joined retirement. See handoff for measurement scope.
- [x] Approved pinned vLLM restore and actual optimized original-source
  HTTP C1/C8 on X2, all three models 81/81 exact IDs/usage and retired.
- [x] Native HIP V2 compact device feedback (f79dce28): actual original
  singleton/cohort differential and all three C1/C8 public canaries
  passed. Existing width/alignment, resource and receipt owners retained.
- [x] Fresh paired 0.8B C1/C8 optimized baseline through existing owned
  comparator; c0440c15 honors configured foreground shutdown grace.
- [x] Fresh paired 2B C1/C8 optimized baseline before row-region change:
  all 64 measured requests exact, 8 owned provider retirements.
- [x] Native V2 row-region A/B via ordinary public serving on both small
  models, C1/C8 and output3/16, actual counters and exact output IDs.
- [x] Fresh paired 27B C8 at 54b2c910: 5.8652/13.51425 native/vLLM
  tok/s, 32 exact timed requests, 4 accepted provider retirements.
- [x] Fresh paired 27B C1 at retained 54b2c910: 2.25575/3.82090
  native/vLLM tok/s, 32 exact timed requests, four accepted
  provider retirements and original idle VRAM restored. C1/C8
  coverage complete for 27B; throughput, not numeric/state parity.
- [x] Full assembled gate completed at UX-11D closeout:
  2620/0/112 (327 Rust suites across exact unchanged-source resumes);
  acquisition/serving/release passed. Temporal/state/paged/prefix
  work remains measured Phase3 work; see CURRENT_HANDOFF.

### Ordinary serving benchmark / bounded Phase 2 exit — 27 Nov

- [x] Extend existing ordinary benchmark, comparator and matrix to
  Responses single-text SSE with exact terminal validation; normalize
  usage for all three routes, keep absent legacy counts unknown and
  preserve the original metrics/clock distinctions. Document user CLI.
  Source-free benchmark/comparator/owned-lifecycle/matrix pass.
- [x] Actual canonical CPU listener with existing Qwen0.8B GGUF,
  two aliases/one owner,2 workers x1 active, context128/output8.
  Four varied t0 requests per cell; Chat C1/C2, Responses C2 and
  explicitly preframed Completions C2 exact output/usage/finish;
 16/16,128 output tokens, native peak2, joined retirement. Initial
 harness corrected scheduler-step versus registration request counts.
- [x] Final assembled gate: 2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed.
- [ ] Phase 3 fresh matched optimized ROCm/vLLM original-source
  0.8B/2B/27B campaigns; L5 authoring, X2 execution only. Missing
  media/encoder qualification remains separate, no acquisition.

### Current continuation — 22 Nov 2026

- [x] Fresh baseline capture is complete and canonicalized in
  ../../docs/CURRENT_BASELINE.md. It covers L5 optimized vLLM CUDA + current
  ZeroGravity CUDA for0.8B/2B, X2 configured-envelope matched vLLM ROCm +
  ZeroGravity HIP for0.8B/2B/27B, and exact L5 27B SSD-streamed CUDA. Do not
  revive historical eager-vLLM, Podman/FUSE, old provider matrices or superseded
  benchmark artifacts for implementation decisions.
- [x] The reusable Nix vLLM provider supports both CUDA and ROCm. ROCm real serving
  includes the pinned Triton host-compiler seam; fresh physical runs retire cleanly.
- [x] Current HIP decode cohort: aligned cached-decode rows reuse the existing
  scheduler/publication authority and share projections, row-wise activation/QK/rotary
  work, plus the 18 GDN layers' Conv4 update. Conv4 uses one bounded 2/4/8-row CubeCL
  launch over the original independent prior/candidate state buffers—no staging and no
  new root authority. Physical0.8B C4/C8 stays exact/replay-stable/lane-invariant with
  zero refusals at13.297/13.351tok/s (+10.37%/+9.98% versus clean batch-1), using
  32,086/61,278 forward dispatches per wave.
- [x] Recurrent GDN direct-private-state cohort experiment: signed `11f692b` added
  reusable row-aware recurrent kernels and a Qwen HIP selector without dense state
  gather/scatter. On A1 gfx1150, the unchanged existing population benchmark (temporary
  PCI identity adaptation only) stayed exact/replay-stable/lane-invariant with zero
  refusals. Warm C4 baseline14,080.01ms vs candidate14,046.02ms (~0.24% better);
  C8 baseline23,916.51ms vs candidate24,354.49ms (~1.83% worse). Dispatches fell
  47,758→45,562 per C4 wave (~4.6%) and87,398→82,610 per C8 wave (~5.5%), proving
  launch reduction alone was not an end-to-end win. Signed `7fcc9c4` removes only the
  selector/load-time preparation and keeps the correct source-level cohort kernels plus
  row-generalized B1 primitives dormant. Final public A1 B1 `run-rocm` still passes and
  retires to the exact KFD baseline.
- [x] HIP singleton C1 localization/first projection cut. Temporary execution-only
  instrumentation on A1 finds cached decode4,474 dispatches/token: projection3,360
  (~75%), GDN360, residual-RMS480 and all other groups smaller; prefill is9,080 with
  projection3,360. Recurrent B1 cuts `69630ec`/`0d201ff` reduced dispatches
  18,028→17,992 but did not improve warm wall time; `879bee7` rejects those consumers
  while retaining their reusable private-state/fused-coefficient kernels. `4070610`
  writes active=1 projection matrices directly into their final combined-output subview
  when logical leases are distinct, eliminating one scatter launch per matrix. It stays
  exact/replay-stable and improves A147+3 warm mean ~6.401→6.359s (~0.65%) with
  dispatches18,028→17,653; the decode-heavy16-output cell improves
  ~32.070→31.350s (~2.25%) with76,190→73,384 dispatches. Broader post-pack alias
  permission (`fdc5a8e`) added no structural reduction and `baf4c9f` restores the narrow
  contract. `ec6fb57` coalesced singleton projection status per matrix and cut47+3 to
  14,557 dispatches / output16 to53,310, but the stronger decode-heavy wall time was
  ~31.518s, slower than `4070610`; `d15b02f` keeps that correct model-neutral alternate
  as an explicit dormant method while restoring per-tile status selection.
- [x] Further singleton projection alternatives are retained but not selected.
  `e1701e7` reused one packed activation across matrices in a Projection node and saved
  144 dispatches per47+3 wave, but warm mean regressed~6.359→6.613s (~4.0%);
  `1d49ec7` restores per-matrix packing and keeps `enqueue_rows_prepacked` dormant.
  `5d51896` factors one exact shared CubeCL projection reduction and adds a certified
  sibling that ORs validity directly into flight status. It remains exact and cuts
  47+3 dispatches17,653→14,182 and output16 73,384→50,504, but warm means are
  ~6.419s/~31.886s versus selected~6.359s/~31.350s; `90537b6` removes the Qwen
  selector/load-time preparation while retaining the shared core, certified kernel and
  certified enqueue primitive dormant. Fewer launches are not the governing cost here.
- [x] Temporary cold-accounting probe on A1 explains its streamed0.8B profile under
  the explicit14GiB benchmark envelope: weights=1,503,789,056B, workspace=38,384,640B,
  root=45,809,664B ×18, while native-device admission alone is9,663,676,416B
  (=8GiB `MODULE_OPAQUE` +1GiB `MAX_CODE`). HIP reports15.232GiB total /15.221GiB
  free; resident0.8B under the current charge would leave only~17MiB total headroom,
  so do not force it. Production `run-rocm` derives an explicit total from HIP current
  free memory minus configured headroom; X2's canonical24GiB envelope may therefore
  have different residency and must not inherit A1-streaming conclusions blindly.
- [x] Qualified gfx1150 native-module accounting and small-model residency (`c5b3fad`).
  Reused the existing physical native lifecycle instead of adding a fixture corpus.
  Temporary A1 adaptation of that qualifier passed four cold compile/load/launch/unload
  cycles on exact `hip-kernel_gfx1150`, ROCm+driver70253211, RTC9.0, including second
  live-set refusal and clean final retirement. Four probe modules total81,396B ELF load
  segments; observed first cold compile/load delta is ~149MB and first launch adds~8.4MB.
  The complete real Qwen0.8B catalogue then prepared92 modules with7,843,872B retained
  host bytes and2,398,636B source-derived load segments; observed native prepare delta
  is150,908,928B. The retained policy keeps a conservative1GiB opaque allowance (>6×
  measured first-use delta) only for integrated gfx1150 nominated by cold device facts;
  the actual actor must then exactly match fingerprint/compiler options/runtime/driver/
  RTC before any compile/load. Every mismatch and every other HIP source device keeps
  the existing8GiB fallback; public device-free preflight also stays conservative.
  Under the exact same14GiB A1 envelope, weights become resident.47+3 dispatches fall
  17,653→9,817 and stable elapsed values are ~0.53–0.56s (one~0.895s outlier) versus
  selected streamed~6.359s. Decode-heavy output16 falls73,384→31,592 dispatches and
  warm mean~31.350s→~0.962s (~32.6×), exact/replay/lane-invariant with clean retirement.
- [x] Re-localized the resident gfx1150 path with the existing population benchmark.
  Exact `fd4611e` C1 decode is1,675 dispatches/token: projection561 (~33.5%),
  RMS/residual-RMS489 (~29.2%), GDN360 (~21.5%), QK/rotary150 (~9.0%). Prefill is
  6,467 dispatches. Warm47+3 C1 is~0.541–0.551s; C4~1.978–2.010s; C8
  ~4.044–4.584s. C4 modestly improves per-request goodput; C8 is not clearly better.
  A1 has no matched vLLM baseline; the maintained vLLM matrix is X2/gfx1151, so do not
  compare raw A1 latency against it.
- [x] `ffd5ff8` adds a model-neutral `residual_squares` RMS first pass and selects it
  for `ResidualRms`: materialize the exact `bf16(add(x, prior))` residual and square
  that same rounded value in one launch, then reuse the unchanged RMS sum/scalar/
  normalize/weight/store cascade. The standalone residual kernel remains reusable.
  Dispatches: C1 47+3 9,817→9,673; C4 32,082→31,794; output16 31,592→30,824.
  C4 warm mean~1.994→1.973s and output16~0.962→0.951s (~1.1% each), exact/replay
  stable. C1 timing was noisy, so it was not used as the acceptance signal.
- [x] Rejected two broader RMS launch fusions without discarding their reusable pieces.
  `b44a55c` shares one exact `scalar_value` implementation between the retained standalone
  scalar kernel and a four-stage `scalar_cascade`. It cuts47+3 dispatches9,673→8,260 and
  output16 30,824→26,330, but output16 warm mean regresses~0.951→1.001s (~5.2%).
  `11e61f8` restores the selected separate-stage consumer and keeps the cascade dormant.
  `9040492` adds an exact `normalize_weight_store` tail and alternate fused-tail launchers;
  output16 dispatches fall30,824→28,314 but warm mean regresses~0.951→0.963s (~1.3%).
  `654adbb` restores the selected separate vector tail while retaining normalize/weight
  helpers, fused-tail kernel and alternate launchers dormant. HIP+Qwen and all-features
  compile pass on the final disposition.
- [x] Localized actual resident gfx1150 GPU time with CubeCL/HIP's existing device-event
  windows; the probe was temporary and serialized, so use it only for relative family
  ranking, not serving latency. On current `a5c57c` steady cached decode, projection is
  ~19.8–21.5ms/token (~60–62%), GDN~6.6–7.5ms (~20–22%), RMS~3.0–3.4ms
  (~9–10%); prefill projection~296ms vs GDN~156ms. Inside projection, output16 totals
  pack~22.2ms, exact GEMM~561.1ms, status~21.0ms. Top GEMM shapes:3584x1024
  ~171.8ms,6144x1024~103.1ms, head248320x1024~81.7ms,1024x3584~75.1ms,
  1024x2048~54.9ms. Clean current output16 timed mean is~0.955s (1.002/0.908s).
- [x] `072b791` retains an exact wave32 projection sibling: one thread computes the
  original lane and lane+32 partials independently, then performs the same CPU64
  +32/+16/+8/final reduction. Selection was tested only in a disposable A1 archive.
  Reject the gfx1150 consumer: serialized GEMM time561.1→577.7ms (~3.0% slower) and
  output16 timed mean~0.955→1.101s (~15.3% slower), exact/replay-stable. Primitive stays.
- [x] `253a565` retains an exact model-neutral rows2 projection primitive: one64-thread
  workgroup computes two adjacent rows, sharing only the packed activation load while
  each row keeps its independent64-partial FMA/reduction/rounding/status contract.
  The gfx1150 consumer is rejected before whole-model A/B because direct device time
  does not give a stable useful selector.3584x1024 flips from~22.9% faster in one run
  to~17.6% slower in the paired repeat;1024x3584 is~24% slower; head248320x1024
  is~4.4% slower. Expansion shapes6144x1024,2048x1024,4096x1024 gain only
  ~2.6–2.9%. Rows1 stays selected; rows2/rows4/wave32 remain reusable dormant.
- [x] Probed two exact inner-K64 alternatives and retained both primitives without
  selecting them on gfx1150. `55477b4` adds paired packed-word delivery via
  `plane_shuffle_xor`; arithmetic/reduction are unchanged, but direct device time
  regresses3584x1024 65.20→153.73ms (~2.36x) and6144x1024 42.82→87.91ms
  (~2.05x). `ba8c5ea` adds a projection-specific packer that publishes the same final
  input status bits once plus an input-certified GEMM sibling that skips only the
  repeated activation exponent check. Paired same-commit timing is3584x1024
  61.786→61.422ms (~0.6% faster) and6144x1024 38.045→45.533ms (~19.7% slower).
  No whole-model A/B; canonical rows1 remains selected.
- [x] Weight-finiteness investigation: VerifiedMatrix/source windows and completed
  resident upload authenticate bytes/geometry, not finite BF16 values. The CUDA
  qualification finite-window check and tied-table check do not cover HIP resident
  projections. No new verifier; keep both operand checks. `d717c7b` retains exact
  full-K64 packed-index hoisting; no FMA/reduction/status changes. A1 direct synthetic
  A/B passed bit-exact accumulator/rounding/status including nonfinite operands and
  strided multi-request output. Clean repeat (six paired96-launch HIP device-event
  windows):3584x1024 8.313→7.481ms (-10.0%),6144x1024 13.377→12.193ms (-8.9%);
  first repeat was noisy. Same-binary real0.8B resident C1 47+16 A/B `224085b1`
  (14GiB, ABBA, two fresh loads and eight timed waves per variant) warm means
  924.5→830.2ms (-10.2%); all output IDs identical, replay exact, dispatches30,824
  unchanged, zero failed quanta, clean retirement and original KFD owner set.
  Select hoisted traversal only for the qualified gfx1150 resident HIP policy,
  immutable in the prepared operand and shared by native catalogue/launch.
  Canonical and prior alternatives remain reusable; temporary probes/switches removed.
  Final production CLI at `3be8a812` generated all16 tokens from the same raw prompt,
  clean KFD retirement. Formatting/architecture passed.
- [x] `c89d0ee7` restores combined backend feature boundaries: distinct
  Bf16TextObserver producer/KV callbacks vs TextObserver invocation frames; shared
  HIP keeps the original8GiB opaque allowance and exact X2 environment validation,
  with optional source native policy rather than a single-source loader dependency.
  Retained CUDA-native primitives use the existing exact-length check under
  cuda-native. CPU-free CLI routing test expects early unsupported refusal; the
  renamed eight-session lifecycle filter now runs its two original tests.
  Combined HIP/Vulkan/CUDA-native compilation, affected CLI/refusal tests,
  architecture and GPU feature boundary gate pass; corrected lifecycle filter passes2/2.
- [ ] Full isolated check.sh proceeds through CPU Clippy but stops at
  cache_prepare::role_and_staging_admission_fail_without_model_source_allocation
  (expected Error::Limit assertion). Investigate this separate CPU cache boundary
  before claiming the full gate. CUDA physical provider/correctness unchanged.
- [x] Re-localized the selected resident gfx1150 path at `fd02260` using the
  existing CubeCL resolved device-event observer and population harness; temp
  probe removed. Two physical runs complete exact 47+1/47+16 greedy prefixes,
  replay, zero failed quanta, and original KFD owner set. Repeat ABBA subtraction
  (mean16-output minus mean1-output divided by15) gives ~37.27ms/token summed
  serialized device kernels (first run~37.15ms). Projection19.48ms (~52.3%),
  RMS7.35ms (~19.7%), GDN6.73ms (~18.1%), other2.15ms, attention/KV1.28ms,
  rotary0.27ms. GEMM17.07ms; next individual non-projection hotspot is GDN
  key_reduce3.10ms (36 launches), then RMS scalar2.73ms. Prefill+first output
  sums~386ms (projection200ms, GDN122ms). Not an end-to-end latency measurement.
- [x] `7d0b395b` adds exact model-neutral GDN key_reduce_subtotals: one256-thread
  workgroup computes eight original16-term subtotals for32 adjacent output
  values, one LDS barrier, then the original sequential carry and shared
  rounding/status helper. No global scratch or state-owner changes; scalar
  primitive remains. Direct gfx1150 values2048 A/B against scalar and CPU
  matches finite bits for both output modes (signed zero/subnormal included),
  nonfinite status and NaN classification. Six paired96-launch device windows:
  FP32 5.814→4.332ms (-25.5%), BF16 6.011→4.340ms (-27.8%).
  Actual resident0.8B 47+16 A/B `7d3a130b` (C1,14GiB,ABBA,12 timed
  waves/variant): scalar836.7 vs parallel830.4ms mean (~0.75% lower);
  medians841.4/823.9ms, ranges809.9–864.0/789.9–911.4ms. Both paired
  process means favor parallel by <1%; not a sufficiently robust request-level
  benefit for extra selector wiring. Keep scalar selected and parallel sibling
  reusable; remove temporary selector/catalogue/probe and benchmark adaptation.
  All16 greedy IDs/replay exact, dispatches30,824/request, zero failed quanta,
  clean retirement and original KFD owners.
- [x] RMS scalar review: four tiny passes (<=64 groups) and prior cascade/tail
  fusion losses; no compelling arithmetic change selected. `6f2ededf` adds
  the exact two-barrier CPU64 projection subtree sibling over the selected
  hoisted traversal. Eight disjoint subtrees preserve every +32/+16/+8 add,
  final carry, rounding and status; no new scratch or owner. Physical A1
  direct A/B matches all accumulator/rounded/status bits, including signed
  zero/subnormal inputs, strided multi-request output and nonfinite operands.
  Six paired96-launch device windows (current→candidate ms):3584x1024
  7.453→7.367,6144x1024 12.343→12.345,1024x3584 8.378→8.367,
  2048x1024 4.372→4.310. Gains <=1.5%, mixed individual pairs; no
  whole-model A/B justified. Retain both exact siblings; production selector
  unchanged and temporary probe removed. Original KFD owner set restored.
- [x] Recover actual gfx1151/X2 execution and qualify native accounting.
  The installed CLR7.2.4 works with its glibc2.44 loader and matching libraries;
  the locked Nix dev-shell input remains unavailable locally. Reuse the original
  four-cycle lifecycle: `42d4703d` checks second-live-set refusal and unchanged
  ownership instead of obsolete error wording. All four cycles pass; observed
  peak incremental physical VRAM~194MB, clean original retirement.
  Temporary catalogue observation (`11a44d60`, removed) measures complete
  0.8B/2B/27B native sets:93/90/95 modules,~2.4MB load segments each,
  incremental physical VRAM168.116/168.059/168.153MB. Actual C1 at the original
  24/24/75GiB envelopes:12.508/6.977/0.539 output tok/s, exact IDs/replay,
  no failed GPU quanta, clean retirement. `38f20ca3` qualifies 1GiB opaque
  for integrated gfx1151 on the same runtime/driver70253211,RTC9.0 tuple.
  The 1GiB source-derived code bound is unchanged. Cold version observation
  preserves 8GiB fallback for unknown runtimes/architectures; the actor
  revalidates its exact fingerprint/compiler options and versions before load.
  Distinct policy variants initially preserve gfx1150-only hoisted projection selection.
  Device-free and original finite/shared qualification keep conservative accounting.
  Final `38f20ca3` real2B at14GiB and real27B at68GiB pass exact output/replay,
  9,673/36,741 dispatches per request, zero failed quanta and clean original
  retirement; warm mean434.714/5,556.005ms. Actual native charges
  1,076,111,858/1,076,230,179B; original-envelope throughput essentially
  unchanged. GPU feature/CPU Clippy gates pass; full check.sh stops on the
  pre-existing CPU cache admission assertion.
- [x] Final-policy X2 C4/C8 recheck, both models at24GiB/configured width8:
  0.8B13.743/13.482 tok/s,2B7.842/7.641 tok/s. Exact identical-lane output,
  replay, actual fused decode cohorts (two per wave), zero failed quanta;
  31,794/60,790 dispatches per wave; clean original retirement.
  Against retained matched vLLM, C8 gaps remain~16.3x/~18.4x.
- [x] X2 actual device-event localization (`533c72c`, temporary observer removed):
  0.8B C1 prefill+first output199.62ms (GEMM85.44, GDN triangular32.83),
  cached23.65ms/step (GEMM10.21); C8 prefill1,589.56ms (GEMM680.35,
  triangular262.65), cached87.68ms/cohort step (GEMM31.04).
  2B C1 prefill332.48ms (GEMM214.79, triangular33.01), cached41.14ms
  (GEMM25.98). C8 prefill remains independent; cached cohorts share only
  two additional decode invocations for47+3. Exact prefix/replay/retirement.
- [x] `f7ebf647` retains model-neutral `project_cpu_bf16_requests`:
  two/four independent input rows share packed weight loads, keep each
  original K64 FMA/reduction/status tree; partial request tiles and strided
  output supported, no additional global scratch or owner. X2 direct A/B
  bit-exact accumulator, rounded output, flags including nonfinite operands
  and strided tails; all8/47-row tile2/4 cells lose device time. Keep sibling
  dormant. The same direct A/B finds the existing hoisted sibling wins all
  twelve (four shapes x1/8/47 input rows) by6.4–48.9%, every4-pair mean
  positive. Select the existing primitive instead of new consumer plumbing.
- [x] `c1cd04f3` real0.8B/2B same-binary ABBA,24GiB,active8,configured
  width8,47+3, four timed waves per variant/cell. Mean request latency
  C1/C4/C8 0.8B238.514/872.431/1787.195→211.895/765.040/1540.048ms;
  2B420.655/1533.845/3153.334→388.041/1389.398/2848.838ms.
  Every candidate beats fastest same-cell baseline; exact IDs, replay,
  lane invariance, unchanged dispatches9,673/31,794/60,790, no failed quanta,
  clean original retirement. `99eb7990` selects hoisted traversal for
  both qualified integrated gfx1150/gfx1151 resident policies, no new
  owner/selector machinery. All temporary observers/runners/env switches
  removed. Final unchanged benchmark0.8B24GiB/27B68GiB passes at
  mean211.004/5,376.029ms with exact outputs, replay, unchanged dispatches,
  zero failed quanta and clean retirement. GPU feature boundaries/CPU Clippy
  pass; full isolated check.sh stops at the same CPU cache admission assertion.
  See CURRENT_BASELINE.
- [x] `393d0f56` retains reusable exact `mul_then_add_normal` (separate
  FP32 product and add with guarded normal path, exact zero-product sign,
  widened fallback) and shared-body guarded triangular solver. No change
  to sequential64-row dependence, four-accumulator tree, final subtraction,
  status or scratch. Direct gfx1151 A/B16 heads, six paired16-launch windows
  47 active/padded64 26.365→9.737ms (-63.1%), full64 17.217→9.162ms
  (-46.8%). Both complete matrices finite bits exact, faults/status and
  NaN classification match, original retirement. Existing arithmetic
  scalar-body test extended by one comparison; both denormal modes pass.
- [x] `cd86a965` actual same-binary ABBA,0.8B/2B C1/C4/C8,24GiB,
  active8/configured width8,47+3, four timed waves per variant/cell.
  Means0.8B211.801/765.845/1545.560→191.113/681.951/1378.619ms;
  2B389.243/1386.046/2841.161→370.777/1302.572/2677.231ms.
  All six means improve4.74–10.95%, exact IDs/replay/lane invariance,
  unchanged dispatches9,673/31,794/60,790, zero failed quanta, clean
  retirement. `4a5961da` selects guarded triangular only on qualified
  gfx1151, cold immutable choice shared by catalogue and launch. Canonical
  and original independent qualification paths retained. Temporary direct
  probe/benchmark adaptation/env selector removed. Final unchanged C1
  0.8B24GiB/27B68GiB canaries pass at190.322/5,301.120ms warm means,
  exact IDs/replay, unchanged dispatches, zero failed quanta, clean retirement.
  GPU feature boundaries/CPU Clippy pass; full isolated check.sh stops at
  existing CPU cache admission assertion. See CURRENT_BASELINE.
- [x] Shared HIP prefill composition: `2ed9c10f` generalizes the existing
  cohort traversal/admission/completion owners to aligned equal-length
  2..64-token prefill chunks, same output policy, private state roots;
  one-token tails stay singleton. Flatten projections, gather terminal
  rows, extend only required arena/scratch slots, preserve capacity fallback.
  `282a3437` / `2eee25fa` share stateless operators and direct single-matrix
  output. Untiled C8 locality loss motivates `fd914f63` resident128-token
  projection tiles (streamed operands remain whole-cohort).
  Real0.8B/2B C4/C8 exact outputs, three actual fused cohorts/wave, dispatches
  29,564/55,695 versus31,794/60,790, warm means657.981/1283.333ms and
  1249.184/2531.391ms,3.5–6.9% lower versus retained previous checkpoint.
  Distinct-prompt singleton differential (`47b9f6f6`) passes22,922,240
  exact FP32 state/logit words including state-only continuation, terminal
  discard/replay; `74619a0b` real SDK multi-chunk regression passes with
  observed state-only fusion. Clean retirement. See CURRENT_BASELINE.
- [ ] Next HIP priority: localize shared prefill device costs after tiling.
  Keep actual shared composition; target remaining private GDN/conv/attention
  or projection throughput where measured. No speculative selector machinery
  or fixture proliferation. Restore unavailable pinned vLLM closure separately
  for fresh paired runs; no acquisition/repin merely to benchmark.
- [ ] Parallel CUDA correctness unit: localize and fix the deterministic C4/B8
  identical-lane divergence before using wider CUDA throughput as accepted evidence.
  The existing population benchmark is the reproducer; do not add a fixture corpus.
- [ ] After each coherent fix: rerun only the smallest real-model cells needed to
  prove correctness and compare against CURRENT_BASELINE. Prefer measured hot-path
  work over additional evidence administration.

- [x] `c282f20` restores HIP-only source-profile compilation after a shared CUDA
  optimization accidentally gated the model-neutral packed-BF16 numeric-zero
  greedy kernel behind `cuda-cublas`; stale HIP test/support profiles now specify
  `native_rows: 0`. X2 compile/link validation passed for `zerogravity-gpu`
  `hip-source`, `qwen_hip_sdk` `qwen35-hip,serve`, `fabric_sdk`
  `qwen35-hip,serve`, and the temporary release 27B SDK/HTTP diagnostic.
- [x] Re-established tiny X2 physical HIP health before another large-model
  campaign. X2 was first synced to exact l5 `2caf304` without push transport. A
  temporary self-validating HIP C++ smoke was built with the installed CLR 7.2.4
  toolchain plus the ROCm device-library store referenced by that CLR, then run
  only through `python3 -B scripts/native-gpu.py -- ...`. It exited 0 on the
  AMD Radeon 8060S (`gfx1151`): one device, 256 exact `i*17+5` output words,
  checksum `556160`. Post-run VRAM returned to
  `272351232/103079215104` bytes, GPU busy was `0`, no KFD client remained,
  and the dotlink cgroup still reported `oom=0`/`oom_kill=0`.
- [x] Localized the earlier tiny-smoke failure away from HIP runtime itself.
  Focused Rust test builds were externally terminated without an exit code both
  inside and outside `native-gpu.py`; a plain `hip` unit-test build did complete
  and link in about 2m15s. No cgroup, kernel-log or systemd-oomd evidence of OOM
  was observed. A temporary source-gate experiment was discarded, and all smoke
  sources/binaries/sync bundles were removed; tracked source remains `2caf304`.
- [x] `134a571` repairs a second HIP-only cross-feature compile leak: the broad
  batch-KV qualification surface no longer invokes the CUDA-only private-BF16 KV
  physical qualifier without `cuda-cublas`. Exact l5 HIP qualification check and
  X2 release context-diagnostic build pass.
- [x] Localized the current 27B blocker before serving. Exact X2 canonical
  27B source/cache/plan `cache-preflight` passes host-only with source unchanged,
  but the canonical runtime source/tokenizer test is externally terminated twice
  with no GPU/error/OOM evidence. A fresh explicit75GiB current-main HTTP
  diagnostic likewise dies during model load before first HIP allocation; no HTTP
  status is produced. Historical R9/R10 HTTP504 predates the 8 Nov
  `d16f096` resident-budget plumbing and exercised the ~240s streamed path.
- [x] Isolated the runtime host path further. Exact canonical27B tokenizer
  construction/serving inventory is green; a smaller host-only exact-source probe
  authenticates all18 shards and completes Qwen binding/seal/1K plan. Signed
  `b0cf0b2` removes a redundant initial55.6GB cache snapshot payload hash by using
  an explicitly non-authoritative descriptor lease; all consumed metadata/shards
  keep their downstream SHA authentication and normal `SnapshotLease` stays fully
  verified.
- [x] The full runtime host path is stable when the X2 execution wrapper remains
  alive: an optimized full-runtime unit-test binary completed the exact canonical
  source/tokenizer/final-reader test in75.20s with source plan true and no GPU.
  Earlier silent deaths were execution-envelope/build artifacts, not evidence of a
  Qwen source bug; no source weakening followed.
- [x] Retried the next authorized reference-free liveness gate: exact snapshot +
  explicit75GiB resident budget + public HTTP route + exact47-token synthesized raw
  prompt, under the unchanged180s server deadline and private native-GPU namespace.
  The run reached HIP allocation (~31.376GB VRAM, busy6%) but the entire isolated
  process disappeared after ~10..12s despite an external heartbeat, before any HTTP
  status. This establishes allocation progress only, not HTTP/numerical acceptance.
- [x] Host-global KFD sysfs exposes one existing process entry `2406838` with
  31,098,232,832 bytes VRAM and six queues (`pasid=0`, zero occupancy/faults).
  **Do not attribute that owner to the failed ZeroGravity run.** X2 is a shared
  GPU host and also runs Ollama/model workloads outside the Bubblewrap PID
  namespace; sandboxed `/proc` cannot map the KFD owner back to its host process.
  The previous “stranded ZeroGravity allocation / dirty GPU” interpretation is
  retired.
- [x] Generic execution plumbing is not the10..12s boundary: an otherwise matched
  durable Job/Bubblewrap/`nix develop`/`native-gpu.py`/nested-unshare control
  stayed alive35s and exited0. Dotlink's device pins are `O_PATH` mount
  capabilities, not DRM/KFD clients. The failed75GiB liveness run did reach
  ~31.376GB total device usage before the isolated process disappeared, but shared
  baseline overlap means that total cannot be assigned to ZeroGravity.
- [ ] Treat X2 as a **shared physical resource**, not an exclusive test card.
  Record VRAM/KFD state before each run, execute only when the requested workload
  fits the currently available capacity, and verify only ZeroGravity's incremental
  process/VRAM/queue delta retires afterward. Existing KFD owners/VRAM remain
  other-workload baseline. Never reset/reclaim/restart/kill those owners merely to
  create an empty GPU. Missing27B/populated1K/2K references remain a separate
  numerical-acceptance blocker. **20 Nov update:** a near-empty274,448,384B/0% X2
  baseline was available and exact-current source plus the accepted private child-net
  wrapper were prepared successfully, but both installed clr7.2.4 closures fail
  `dlopen` because their LLVM22 requires GLIBC_2.44 while the current locked shell is
  glibc2.42. No HIP allocation occurred. Treat X2 ROCm model execution as environment-
  gated until that closure is repaired; do not weaken isolation or substitute SDKs.
- [ ] L5 remains the source/repository authority. X2 is execution/testing only and
  must be synced to the exact current l5 `main` before physical work; do not push
  merely to transfer local commits.

### Expanded owner mission — 30 Oct

- [ ] Finish ordinary correctness on `pvl-l5` CUDA `.8B`/`2B` through genuine
  active-context fit, and `pvl-x2` ROCm `.8B`/`2B`/`27B`. Current finite
  references/capacity checks do not fill missing routes or populated contexts.
- [ ] Qualify real C1/C4/C8/C16/C32/C64 scheduling, independent state, faults
  and shutdown; place higher concurrency on capable hardware, especially x2.
- [ ] Then optimize and execute every feasible matched vLLM cell under the
  [expanded campaign](BENCHMARK_CAMPAIGN_2026-10-27.md). Per-run wins are the
  goal; preserve losses, active/offered widths and resource asymmetries.
- [ ] Use x2 resources as needed; continue without routine permission prompts.
  Only consequential external dependencies/decisions justify stopping to ask.
  This supersedes the earlier blanket benchmark deferral, not correctness gates.

### Reviewed continuation — 29 Oct 2026

- [x] Current `main` ordinary Qwen CUDA is integrated but qualification-only: source-derived projections/attention/GDN, one resident queue/flight/completion/quarantine path, one `StateRoot`, explicit provider shutdown and source-free cancellation/fault ownership.
- [x] Approved `.8B` source is accessible and exact at revision `2fc06364715b967f1860aea9cf38778875588b17`; the 1,746,942,600-byte shard hashes to `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`.
- [x] Recover `.8B` N1 native/reference inputs offline: retained canonical images plus exact whole SM80 FlashAttention modules extracted from the pinned local reference image, original cuBLAS providers, 28 resources matching current Rust identities. All 11 approved model members verify; maintained bundle validation and isolated structural preflight pass. No deleted run trees restored.
- [x] Fresh phase-1 cached47→50 capture passes with the existing explicit 8 GiB reference fixture host profile; 1,008 source windows retire. Preserve the original 4 GiB admission failure. Ordinary host/device allowances remain unchanged.
- [ ] Owner resumed. Owned GEMM/RMS/rotary/attention now pass exact ordinary `.8B` cached47→50: full logits/all42/natural feedback and normal shutdown. Normal/fault lifecycle and final gate pass; long-active-context/2B numerical scopes need independent reference inputs; see [numerics](../numerics-and-context/TODO.md). Original cuBLAS private interface remains correctly refused; no alternate allocator or relaxed reference.
- [ ] Then exact ordinary cached47→50 comparison, real after-launch cancellation/fault/retirement/shutdown, admitted context correctness and assembled gate. Reference capture alone closes none of those gates.
- [ ] Owner30Oct: continue through Qwen ROCm (HIP) on `pvl-x2` now; do not wait on wider CUDA reference gaps. Needed approved2B/9B/27B downloads may use canonical XDG cache. No subagents or benchmark detour; serving remains disabled.

### Matched campaign checkpoint — 27 Oct

Design and acceptance: [Qwen3.5 matched serving campaign](BENCHMARK_CAMPAIGN_2026-10-27.md).

- [x] `1921db1`/`1d278ed` extend bounded comparison through C64 and add one
  serial matrix driver. Every complete per-cell report is retained atomically;
  aggregate/cell output aliases and existing outputs refuse unless explicitly
  overwritten. Self-tests are part of `scripts/check.sh`.
- [x] Current-source production CPU Router test passed genuine offered
  populations16/32/64 through two workers×four active slots, real Qwen
  execution/output, queue/active health, host charges, cap refusal/recovery and
  full cleanup. This closes source-free pending/admission scheduling, not the
  missing ordinary CUDA model route. Synthetic scheduler commit `68cbef5` was
  rejected.
- [ ] Extend retained usage/timing for exact context prompt tokens and explicit
  provider-side prefill/first-token timing. Prepare strict canonical47, ragged
  47/57/62/67/72 and 512..32768 workload/lifecycle inputs under XDG state.
- [ ] After ordinary `.8B`/`2B` correctness, cached/fault/shutdown, long-context
  fit and final gate: execute one serial C1/C4/C8/C16, then admitted C32/C64 and
  context campaign with two balanced ABBA/BAAB repetitions; cold and warm stay
  separate. No 27 Oct timing has run.

### Shutdown qualification — 26 Oct

- [ ] Replay applicable original-model/backend shutdown and fault scopes under
  their existing source/device gates before a benchmark qualification claim.

### Current parity and post-parity optimization order — 23 Oct

- Current MAIN/ISO410: continuous34+dynamic2-key KV and compiler-lifetime7
  assembled; source/strict/ownership checks and optimized release5 pass. Actual
  finite B4/lifecycle/retirement/3fault and both-model N1 matrices/faults pass.
  Source6 shared input geometry fixes the old equal-frontier refusal; grouped
  strict/2401frontier checks and optimized release6 pass. Affected finite B4/
  lifecycle/zero-retirement/3fault cases pass. Genuine mixed N1→B4 reaches math
  but differs from same-prior N1 at SSA9/layer0 post-attention residual; earliest
  divergence was unresolved there. Fixture-only diagnostic7 now finds first
  difference at QKVZ2, with identical embedding/InputRMS and all48prior planes
  perrow. Subsequent original same-prior B4 comparison passed below; the old
  cross-width N1 diagnostic remains unchanged. All original owner/group/EOF
  closures verified. Native mixed/refill/fullstate and stock API evidence below
  are distinct from the separate genuine HTTP mixed/refill result below; fullgate
  remains open.
- Fixture-only source8 exported all15 genuine transitions/35events/1,648,529,280B
  including cancel/refill/permutation/N1 bridge. Healthy source/native retirement
  and final host/device0 verified; this is explicitly unqualified numerical data.
  Original same-prior reference3 PASS: all15transitions/30plain+observed calls,
  full42prior+candidate/fullV/24sums/natural bits/control exact, including first
  mixed B4/refill/N1bridge/permutation. All320loadedroles unchanged; final source/
  engine/process/container/group/EOF closure healthy. Explicit state-initialized
  comparison, not an independently generated original public trajectory. Earlier
  adapter failures and N1 cross-width diagnostic remain preserved. Fresh API8
  PASS24offers192tokens/provider/source/owner closure. Wave uses B4 prefill and
  cached B4; ragged remains N1. Separate actual event-driven HTTPv2 CLOSED0:
  5genuine N1prefills, A→cachedB4[50,48,48,48], completedA then replacementE in
  B4[51,51,51,48] through[54,54,54,51]; all5offers36natural tokens match actual
  same-cap original stock.5B4publications/20rows,21GPUcalls/36roots/peak4;
  original source/process/container/group/one-reap/fullEOF closes. Explicit
  A4+BCD/E8 correctness case; stock serial reference reused after v1's missing
  metadata run_id failure, no retag/performance/general cancellation grant.
  Quiet C1/C4 CLOSED0: ZG66.7151/17.5611 vsstock37.3407/49.0326tok/s; all32offers/
  256tokens and four original owners exact. Singlepass preliminary; C4 regresses,
  C8 held. Finite genuine HTTP proof now passed. Separate direct diagnostic4
  establishes79first-use trips consuming3.10167–3.10218s of its3.72236s instrumented
  wave;185total trips/1480spans, all8/64/clock/source/owners exact, later/second
  wave0compiler spans. No quiet-run fraction or new speed claim. Shared admitted
  cold readiness/context accounting is next, preserving original caps and real
  model/root owners; no fake warmup or unpriced cache. Fullgate
  remains last; latest accepted gate16 covers preceding316 only.
- Latest measured finiteB4 source400v4: all8actual calls/fullV/all42states/
  all24boundaries/24dual sums/32outputs and lifecycle PASS; submitted conv/lastFA/
  head unknown retention PASS. Matched API24offers192tokens/provider exact;
  wave8 uses16realB4 flights, ragged remains N1. Same-flight B4 record retirement
  correction now passes fresh actual healthy zero-retirement, lifecycle and all3
  unknown cuts. Fresh API24offers192tokens/provider/source/owner closures PASS.
  Quiet C1 ZG67.2592/stock37.1156tok/s; **C4 ZG11.7555/stock49.4752**, regression.
  All32offers256tokens exact; C8 held until corrected C4 superiority. First-use
  compile specialization is source-confirmed; no measured compiler fraction.
  Continuous33 canonical47 N1→mixedcached47..53/refill/cancel and dynamic2-key KV
  successor advance in isolated checks; actual continuous qualification pending.
  Wider prompts N1. Final fullgate pending, no accepted B4/performance promotion.
- Residual shared binding Sol8 integrated MAIN/ISO316selected paths; bounded40
  analyzed-site cache with real per-invocation provenance and original late
  physical/state authority. Retained witness/site metadata is charged; GPU551/
  provider+default strict PASS. Original release and both models' complete
  source/state/fault/API plus forced-streamed2B faults PASS. Fresh .8B C1/C4/C8
  ZG67.2018/63.8830/60.9713 vsstock37.6230/50.4311/61.6415tok/s
  (+78.62%/+26.67%/−1.09%); all48offers384tokens exact, six original source/
  owner/group/container/full-EOF closures healthy. Singlepass; C8 superiority
  remains unmet. Final isolated gate16 PASS1752Rust/0failed/89ignored/269suites/
  allscriptchecks;316sourcepaths/rootREADME unchanged. Native remains N1; genuine
  BF16 batching precedes further N1 microtuning.
- Previous prepared-recipe release1:314selected source paths; shared source/
  topology semantics with genuine per-invocation provenance, retained host
  charges and warm binding outside cacheMutex. Both models' complete actual
  source/state/fault/API and forced-streamed2B faults PASS. Quiet .8B C1/C4/C8
  ZG64.8742/63.5759/60.7789 vsstock37.9990/49.3562/62.3861tok/s
  (+70.73%/+28.81%/−2.58%);48offers384tokens exact, all6owner/source/group/
  container/EOF closures healthy. Singlepass; C8 superiority remains unmet.
  Full assembled gate15 LAST PASS1752Rust/0failed/89ignored/269suites/allchecks
  after four qualification-only27B example corrections;314sourcepaths/rootREADME
  unchanged. Native remains N1; true B4/B8 and wider parity remain open.
- Previous accepted source checkpoint: shared native/context ownership+Conv4,
  301selected paths; required release both models' complete physical/state/fault/
  API scopes and forced-streamed2B faults PASS. Full isolated gate14 LAST PASS
  1747Rust/0failed/88ignored/269suites/allscriptchecks; source/rootREADME unchanged.
  Its timings remain storage/rings release2. Actual x2 native3+transport12
  pass only their four-kernel/BF16-transport scopes. Canonical47B4 source discovery
  and immutable fullargument capture2 now accepted:7872complete native launches,
  4344records/1262868896B plain-observed exact/all24/all42/fullV/natural. Exact
  finite54tuple catalogue uses two independently healthy original FAimage
  variants; failedcapture1 stays unaccepted, no normalization/receipt retag.
  All original source/owner closures pass; this is expected/native metadata only.
  Genuine188/376-token prefill and same-root
  decode must be qualified before wider batching or performance claims.
- Previous frozen storage/rings release2,287 selected source paths: both actual
  301finite+40natural/fullV/all42states/all5fault matrices and matchedAPI24offers/
  192tokens perprovider exact. Forced-streamed2B headunknown/headcancel verifies
  actual ring lifetime/quarantine. Fresh .8B C1/C4/C8 ZG62.3484/60.7822/57.4249
  vsstock38.0862/49.9539/61.8017tok/s (+63.70%/+21.68%/−7.08%).2BC1
  ZG43.3738/stock37.6126tok/s (+15.32%); full resident head uses explicit native
  4608MiB vsstockrequest4096+KV512/no harddevicecap, host4096/device5120 unchanged.
  All original timing/source/group/EOF closures closed; singlepass/no confidence
  claim. C8 still needs genuine BF16 batching. Strict/core/GPU/provider checks
  pass; full isolated gate12 PASS1734Rust/0failed/88ignored/266suites/allscriptchecks,
  287selected sourcepaths/rootREADME unchanged. Astra handles architecture only;
  shared integration, model/native ownership and batching implementation use
  Sol HIGH in independent lanes. [Current measurements](../cpu-gpu-optimization/SHORT_HF_RESULTS.md).
- Previous frozenpair9: shared prepared keys/cold copy definitions/source metadata
  reuse,260MAIN/ISO sourcepaths, strict focused checks/release PASS. Original
 301edge+40natural/all5fault/matchedAPI checks exact, unchanged device counters/
  fault scalars, cold metadata +1400B within old bound. Quiet C1ZG61.5227/
  stock38.5419(+59.63%),C4ZG62.4174/stock49.6312(+25.76%),C8ZG62.5204/
  stock61.2769(+2.03%)tok/s. All48offers384tokens exact/all6 originalowners/
  source/EOFclosures reconciled. Singlepass only, small C8 margin unreplicated;
  no complete parity/stable-win claim. Full isolated gate11 PASS1724Rust/
  0failed/88ignored/266suites/allscriptchecks,260sourcepaths/rootREADME unchanged.
 2B actual301edges+40natural/all5faults/matchedAPI24offers192tokens each PASS.
  Quiet2BC1 ZG0.5298/stock37.0680tok/s (stock69.97x),16offers128tokens exact/
  both originalowner/source/EOFclosures reconciled. Further2B bands held for
  shared storage/streaming repair: source shows1.017GB head/970uploads+actual
  streamwaits perforward. No full attribution, fit or general parity claim.
- Latest owner sequence: shared-engine reuse first; superior matched .8B C1
  AND C4, thenC8; after allthree superior,2B. Qwen27B/Gemma integration stays
  parallel; their GPU qualification/benchmarks run on pvl-x2 ROCm/HIP. Vulkan
  parity with CUDA is also required. Backend availability grants no HF permit.
- Previous common196path optimization checkpoint: full isolated gate6b
  PASS1713Rust/0failed/88ignored/266suites and scripted checks; new frozenpair6
  real matrix40/all5faults and matchedAPI24offers192tokens perprovider exact,
  independent roots/active8/source/ownedclosure PASS. Quiet pair6 singlepass
  C1 ZG52.0304 vsstock37.1838tok/s(+39.93%), C4 51.6654 vs47.0443(+9.82%)
  opened C8: ZG52.6333 vsstock61.0984(-13.85%). All48offers384tokens exact,
  allsix original owners/full-source closures healthy. Actual peaks1/4/8,
  batchrowsmax1/zero fused rows; no repeated confidence/stable-tail claim.
  No2B promotion; remaining C8 gap is the next optimization unit. The frozen
  independent Gemma matrix resumed after C8 final closure under its original
  deadline. Backend admission changes are outside this frozen binary; latest
  source checkpoint follows below.
- Previous MAIN202source checkpoint adds the tested backend admission/CLI value-
  routing fixes; isolated gate7 PASS1715Rust/0failed/88ignored/266suites plus
  scriptchecks, exact source/rootREADME unchanged. No new timed binary or HIP/
  Vulkan physical support follows. C8 finite-check cohort successor and portable
  backend source/transport work continue in isolated checkouts.
- Latest accepted MAIN/ISO210selected changed-source unit: frozenpair7 actual
  301deviceedge+40natural calls/allfivefaults/matchedAPI24offers192tokens per
  provider PASS, fullsource/originalgroup/container/EOFclosure. All40 calls
  observe83finitecertificate enqueues vs327previous; exact math unchanged.
  Full isolated gate8b PASS1715Rust/0failed/88ignored/266suites/allscriptchecks;
  one test-module declaration formatting-only gate8failure preserved/fixed.
  Quiet matched .8B C1ZG55.0931/stock38.5359(+42.97%),C4ZG53.1955/stock49.3781
  (+7.73%),C8ZG53.4094/stock63.9834(-16.53%)tok/s. All48offers384tokens exact,
  all6 originalsource/ownerclosures healthy. Singlepass/no confidence claim;
  N1math/zero fusedrows and C8superiority unmet. No2B timing. Next source unit
  investigates shared submission/replay vs genuineHFmultirow execution.
  Newer reviewed portable matrix11 plus exact allocator-range correction are
  integrated MAIN/ISO after timed source closure. All12 actual HIP/Vulkan
  transport modes pass with independent ROOT owner/source/binary/EOF checks;
  no arithmetic/model/serving grant. Actor6 merged; frozen pair8 release and
  actual301+40/all5fault/API pass, every dispatch/finite/fault scalar equals
  pair7. Corrected assembled gate10 PASS1715Rust/0failed/88ignored/266suites/
  allscriptchecks, source/rootREADME unchanged. Quiet pair8 C1ZG60.8262/
  stock38.2050(+59.21%),C4ZG60.9697/stock50.6970(+20.26%),C8ZG60.4256/
  stock63.2563(−4.47%)tok/s, all48offers384tokens exact/all6 original owners/
  finalsource closure. ROOT reconciled actual records. Preliminary singlepass,
  C8superiority unmet/no2B promotion; current actor causal diagnostic next.
  The tiny portable6mode foundation passed separately; neither foundation nor
  transport compilation grants HF/backend/model/serving/performance parity.
- Expanded short-HF runtime converged into MAIN, preserving orderedSiLU/PTX
  work. Both actual native matrices PASS: .8B/2B ×47/57/62/67/72 ×8 natural
  calls, exact24 boundaries/42 state domains/fullV/feedback and independent
  roots, refusal/stale/cancel/survivor/final physical0 checks. Genuine67/72
  two-chunk prefill is covered; all327 independent observations remain open.
  Matched .8B HTTP preflight PASS: active8, both populations, all24 responses'
  eight IDs/text/usage/finish exact against stock. All five .8B cached fault
  scopes PASS for each model. Prior MAIN isolated checkpoint check.sh PASS:
  1531 Rust passes/0failed/81ignored/260suites plus18 namespace fixtures and
  complete scripted release/installer/lint/qualification checks. Matched2B HTTP
  now PASS all24 responses/full8 IDs/text/usage/finish/active8/owned closure.
  Owner23Oct reprioritized after quick .8B canonical C1/C4 baseline: optimize
  .8B to beat vLLM first; no2B timing, C8 canceled and full128arms deferred.
  Quick C1 output tok/s ZG0.9557 vsstock38.5021; C4 ZG0.9511 vsstock49.6408.
  All32 offers completed correctly, one warmed-process pass/configuration.
  No confidence claim. Timed owners retired; separate untimed profiling and
  admitted head-residency optimization now active, Qwen/Gemma parallel.
  Test durations are not serving measurements.
- Both new stock-only seq8 quality preflights pass. Stock2B sampled peak5443MiB
  exceeds native's5120MiB physical cap; original stock protocol does not enforce
  that hard device cap. Preserve resource asymmetry in results; no stock5GiB fit
  or equal-resource performance claim. No2B timed arm has executed.
- Previous finite checkpoint22Oct: original .8B canonical47+7 matches all24 boundaries,
  all42 state domains/fullV/actual feedback in the qualified native scope.
  Existing HTTP observes real active2, cancellation and healthy survivor.
  That accepted checkpoint converged MAIN/ROOT; fresh MAIN six SiLU/two original GGUF B2
  workers/canonical HTTP, strictClippy/fullgate and vendor104 guards PASS.
  Full all327 oracle/original GDN tuple, broader two-model/ragged active8 and
  matched performance remain open. [Current numerics](../numerics-and-context/TODO.md)
  supersedes dated partial-layer milestones below.
- Owner reconfirms binding/publication continuation, then matched vLLM timing
  after parity. Parallel recursive primitive/pipeline/profile design is authorized;
  no new framework blocks the current original-engine correctness units.
- [ ] Profile and fix the .8B gap first, then beat the same matched vLLM C1/C4
  baseline without changing source/quality/caps. Broader2B/C8/ragged/repeated
  timing deferred by explicit owner priority; no unnecessary baseline sweep.
  Resident-head candidate passes all40 actual numerical calls/unchanged limits
  and all five fault scopes after narrow verifier recognizer repair. Quiet
  host phase diagnostic8requests/64forwards exact: binding3.629112s/enqueue
  3.021396s, nestedHead0.005158s/zeroH2D/zero checkpoints; original owned closure
  clean. Follow-on host unit passes fresh40+all5faults/14metadata guards/API24
  per-provider exact; strict GPU Clippy PASS. Fresh unprofiled canonical wave8:
  C1 native9.7748 vsstock38.0061 tok/s (6.54748s vs1.68394s); C4 native9.7972
  vsstock49.1130 (6.53247s vs1.30312s). All32 offers/256tokens exact, actual
  peaks1/4, batchmax1, all original owners/source/EOF close. Preliminary one
  pass only; still3.89x/5.01x slower, no certified win. Combined CPU+phase
  diagnostic finds memcmp70.66% of532 user-cycle samples/0lost; actual process
  6.72user+0.66system over6.77396wall. Nested bind3.074109s/enqueue2.945825s,
  complete/readback0.149683s; Head64launches/zeroH2D/checkpoints. CPU fractions
  are not GPU or wall fractions. Investigate deep GDN static-source identity
  comparisons at their shared metadata owner; do not weaken equality/authority.
  Exact static-source equality now preserves all field/content semantics while
  bypassing same-pointer+length text scans. Metadata10/strictGPU Clippy/joint
  release PASS; frozen pair4 passes fresh actual matrix40/all5faults and matched
  API24/24 per provider, exact output/state/owner closure. Fresh unprofiled pair4:
  C1 ZG40.4089 vsstock37.0951 tok/s (1.58381s vs1.72530s), native+8.93%;
  C4 ZG39.2740 vsstock48.2272 (1.62958s vs1.32705s), native18.57% lower.
  All32/32 offers/256tokens exact, original owners/source/EOF closed. One
  preliminary pass, no confidence/tail/fullparity claim. Actual HF batchmax1;
  source-safe B4 integration is under separate investigation, not yet a causal
  percentage attribution. Subsequent pair5 residentembedding reuse passes
  fresh40calls/allfivefaults/matchedAPI24offers192tokens perprovider. Quiet
  C1 ZG48.9151 vsstock38.8841tok/s (+25.80%); C4 ZG49.9998 vsstock50.4721
  (-0.94%), all32offers/256tokens exact/allfour owners/sourceclosed. Native
 64roots=forwards=outputs/432steps perarm/peak1|4/batchmax1. Singlepass only,
  no C4win/confidence claim. Periodic146path MAIN↔ROOT convergence preserves
  parents/freshmtimes; assembled gate5 PASS1645Rust/0failed/86ignored/265suites
  plus complete scripted checks. Later common preparation/cache work requires
  its own assembled gate and fresh physical/API checks. Models parallel.
- [ ] Remaining .8B C4 optimization: source-safe HF physical coalescing/batching.
  Current CLI rejects native_rows, HFloaded batchNone/native_batchfalse and
  worker excludes originalHF; existing B2/B4/B8 BatchProgram requires GGUF F32.
  Reuse root-cohort validation/publication, not incompatible math admission.
  Unchanged N1 completioncohort needs genuine private lanes or registered
  cohort epochs/status taps; shared RMS/value/readback reuse must await actual
  completion. True BF16 B4 needs its own typed arithmetic/source/state lowering.
  Existing genuine47/57/62/67 B1 prefills then four distinct cached frontiers
  provide strong mixed-row/current-root oracles without another capture; test
  row permutations/all24boundaries/all42state/fullV/F32/feedback/fault closure.
  This is source planning; no B4 implementation or causal gap percentage claim.
- [ ] After source/state/natural-serving parity, execute established short
  C1/C2/C4/C8 comparisons with unchanged source/profile/EOS/caps and original
  lifecycle controls. Then apply measured substantial generic improvements and
  rerun those profiles before long contexts and dense27B. Research alone adds
  no throughput/TTFT/goodput result.
- [ ] After the already authorized matched benchmarks complete, implement
  graceful cancellation plus explicit forced/immediate cancellation with bounded
  escalation deadlines. Add hooks for detecting stalled progress, repeated model
  loops and runaway CPU work; allow the supervisor to break them cleanly. Define
  request/session/model scope, cooperative drain versus forced termination,
  timeout policy and observability. Release GPU/native/source resources only
  after confirmed completion/termination; keep unknown work fenced/quarantined.
  Cover disconnect, stuck execution, timeout/escalation and healthy-survivor
  recovery with real physical tests. Owner directive22Oct: defer this extension
  until after benchmarks; it must not delay the active parity/benchmark path.
- [ ] Compose stable leased rows/diff metadata, compact readout, qualified
  production graph regions, exact fusion and true temporal prefill inside the
  existing worker. Price extra graph pools/padding, output backpressure and
  prefill/decode fairness; unknown capture/launch completion cannot eager-fallback
  through a fenced service.
- [ ] Extend full-state branch verification before any proposer: prefix0..K,
  target correction, all recurrent/conv/KV/indexer/draft/RNG/grammar domains,
  EOS/stop and canceled/stale epochs. Compare n-gram/Recall/suffix, compatible
  trained MTP/block drafters and K=0 using useful complete-cycle work, not assumed
  acceptance or source kernel counts. Keep explicit sampler/distribution profiles.
- [ ] Retain profile/shape/layout/source/context-grant compatibility at every
  batch/prefix/graph/proposal boundary; dynamic policy chooses only already
  qualified compatible variants. The user-facing profile combines pipelines,
  while original roots, physical admission and actual completion authorize work.

Research/priorities: [mechanism comparison](../fabric-vnext/PRIOR_ART_AND_REVALIDATION.md),
[optimization tasks](../cpu-gpu-optimization/TODO.md),
[recursive composition](../pipeline-composition/TODO.md).

### Batching and paged-state follow-up — 21 Oct design only

Implementation and acceptance detail: [batching/paged state](BATCHING_AND_PAGED_STATE.md).
Existing GGUF CUDA B2/B4/B8, refill and one-teacher-token prefix waves are
accepted only in their recorded scope; the inspected HTTP path remains
context512/active<=8. The following work is pending, not new qualification
or a change to the active correctness/benchmark/27B order.

- [ ] Integrate both accepted GGUF/reference and newly qualified vLLM numerical
  profiles through the same session/worker/HTTP path. Bind profile/phase/schema
  to compiled plans and cache compatibility; reject incompatible state reuse.
- [ ] Implement original-plan paged KV append and block-table QK/softmax/AV,
  preserving each profile's masks, positions, dtype/reductions and ownership.
  Qualify independent B1/B2/B4/B8, page boundaries and full logits/state;
  allocator/hybrid prefix/COW dependencies live in the
  [memory plan](../memory-and-streaming/TODO.md).
- [~] Extend bounded refill/regroup into fair aged chunked prefill/decode
  scheduling; qualify actual multi-token temporal prefill separately from
  request batching. **15 Nov fair-interleaving sub-slice accepted:** the shared
  engine owns a bounded fair-round policy above existing source/phase wave
  formation. Every eligible decode row is selected first; young prefill is
  deferred without dropping its original state/source owners; after two complete
  deferred rounds the oldest prefill wave must make progress. Round admission
  requires enough logical-token credit for one maximum admitted prefill wave plus
  every active decode row and refuses invalid/unbounded age/budget controls before
  worker/session creation. Focused model-neutral coverage passes 18 wave tests and
  14 worker tests, including owner retention/age rotation; strict engine clippy
  and production `qwen35-cuda`/CLI checks pass. Physical unequal-arrival HTTP
  qualification passes both approved 0.8B/2B CUDA models: B is admitted only
  after A's first actual ID, the first shared B2 cohort is no earlier than A
  output index 4, both sockets remain drained, CPU IDs/text/usage are exact, zero
  failed/refused/cancelled/discarded work, and final device use returns 41MiB.
  The complete `scripts/check.sh` command set is terminal-green on this exact
  source under isolated `native-gpu`: formatting/architecture, full GPU feature
  boundary, CPU clippy/workspace tests, minimal/core isolation, cache/source
  reference, serving/lifecycle, acquisition, release/installer/shell/Nix and
  qualification self-tests all pass. The monolithic connector wrapper itself
  disappeared during ordinary cached builds on repeated attempts without a
  compiler/test error, surviving child, cgroup OOM event or GPU residue; do not
  relabel those wrapper attempts as passes. This fair scheduling sub-slice is
  accepted from the complete constituent gate results. The broader item remains
  partial. The reusable native B2/B4/B8 equal-chunk candidate chain executes
  2..32 host teacher tokens through private candidate domains, keeps original
  session roots unpublished until one final all-row Ready, aggregates
  state/logit/readback/dispatch receipts and publishes one logical root advance
  for the whole chunk. **15 Nov 0.8B B2 functional physical acceptance:** the
  retained small `zerogravity-gpu` qualifier is now `temporal_prefill`, shared
  across B2/B4/B8. B2 proves abandoned 4-token rollback, one-root 4-token state
  publication, one-root 2-token terminal greedy, CPU/B1/full-all42 exactness,
  exact producer and final reserved0. The actual production CLI HTTP path passes
  prompt10 as chunks4+4+2 with CPU ID264/text ` a`, usage10/1, exactly3 B2
  publications, zero failures/refusals and final41MiB.
  **15 Nov temporal production checkpoint:** original2B independently
  passes full B2/B4/B8 resident qualification with CPU/B1/all42,
  rollback/publication/greedy/producer exact and final reserved0; retained bytes
  are 1,589,873,428 / 1,833,045,908 / 2,319,390,868. Two unsupervised B4 runs
  disappeared before temporal work; a heartbeat-supervised run completed exactly.
  Signed `eaec62d` promoted B4 and signed `8e6f14d` promotes **B8**. Production
  HTTP passes original0.8B and2B B4 as three exact4+4+2 B4 cohorts/publications with mixed
  JSON/SSE CPU text/usage exact, zero failed/refused work and clean retirement;
  B8 passes the same exact production contract on both sources. Retained2B B2 HTTP
  also passes. B2+B4+B8 now all select temporal4 with equal-frontier prefill.
  One earlier supervised0.8B B8 attempt remains incomplete. Canonical
  release-profile B2 remains open after another heartbeat-supervised thin-LTO
  build disappeared during CLI compile/link before the test ran, without terminal
  child/Rust/OOM/Xid/residue evidence; do not loop it.
  **Paged-state phase:** `0027c28`/`54340a6`/`1eb6e0f` establish the logical
  table, finite resident page ownership and actual CUDA COW materialization.
  Signed `3ac2059` adds a typed `StateLayout::Kv` page representation plus
  bounded gather-to-contiguous adapter without selecting it in sessions. K/V
  tables have distinct compatibility identities and paired frontiers. Final-byte
  RTX3060 page-boundary proof uses BF16 row512/page4 and a 4-page cap:
  frontiers3/4/5 gather byte-exact to contiguous (dispatches2/2/4), 3->4 performs
  two COW copies, 4->5 shares full first pages/reuses backing, prior state is
  immutable, inactive tails zero, capacity refusal and final retirement pass.
  Lower materialization and submitted-unknown quarantine cells remain green;
  production `qwen35-cuda` composition and strict clippy pass. The implementation
  also separates pre-submit fresh-target validation from post-Ready candidate
  validation, a lifecycle bug found by the first physical boundary attempt.
  At `dc6a188`, canonical session selection was still disabled; that commit adds
  the missing GPU-only bridge needed for the later wiring:
  transient `ResidentPagedKvStaging` exposes the exact old
  `StateBuffers::Kv` ABI, and private page appends can scatter only new rows
  from contiguous candidate staging under the same original flight while COWing
  the partial prior tail from immutable pages. Physical prior3->candidate4 passes
  with gather2, prefix-copy2, scatter-COW2, scatter-append2, no host readback
  after input, exact parent/child bytes and full retirement. The retained boundary,
  materialization and unknown-completion cells plus production composition/clippy
  remain green.
  Signed `53336b3` now lands the canonical `Domain`/root substrate itself:
  `StateBuffers::PagedKv` is a marker, `Domain` retains the actual paged owner
  and exact page lease/generation cohort, validation checks the original
  `StateRequirement::Kv`/source/service/readiness contract, legacy/native
  consumers fail closed, and single-session commit uses the factored original
  publication sequence. Physical roots0->3->4 publish successfully with2 page
  owners per committed frontier, exact displaced parent bytes and final release;
  all prior paged cells plus production composition/clippy remain green.
  **Production selection remains open.** Admission analysis rejects the earlier
  two-staging sketch: paged committed state + full prior staging + full candidate
  staging becomes three state envelopes at full context. Signed `ef9e4d4` now
  lands the one-staging execution contract: `StateBindingMode::KvInPlace`
  requires exact same fresh K/V lease identities for prior/candidate, and the
  actual ordinary `KvAppend` emits zero preparation launches instead of
  zeroing/copying the already-gathered prefix. Physical base3/capacity8 pass
  preserves the prefix, writes the new row exactly, leaves the tail zero and
  retires staging; all retained paged cells and production composition/clippy
  remain green. Next replace ordinary root allocation with hybrid admitted
  vector/page/staging pools, then select the paged route.
  Signed `93468b1` closes the Ready/snapshot semantics first: paged snapshot
  reads are typed, ordered and valid-tail bounded; physical partial/full snapshots
  plus4->3->4 restore pass. Ready classification permits only exact initialized
  full same-plane/index current-root pages as inherited, so3->4 has2 Writes and
  4->5 has2 inherited+2 Writes. The new pure hybrid inventory plan proves
  vector-root + staging + page maxima fit the old roots*state_bytes envelope and
  refuses insufficient active-fork headroom or heterogeneous page geometry.
  At `93468b1`, production selection remained open with physical pool
  construction and explicit page policy still pending.
  Signed `cb57e1d` now constructs the actual vector/staging/page pool owner and
  source-owned installer. Physical vector4+staging1+page24 residency equals the
  old67584-byte root envelope exactly and retires to0. Initial hybrid roots are
  zeroed vectors + empty paged KV; candidate allocation intentionally refuses
  until a current-root-aware path exists. Stable compatibility IDs use explicit
  numerical tags and checked physical/slab/capacity packing.
  Signed `b9b04aa` now lands the one-flight current-root candidate path itself.
  One `HybridCandidateBundle` owns Vector candidate + complete staging + all KV
  append plans; exact access deduplication merges current Reads and submitted
  Writes; gather precedes the unchanged ordinary program, scatter follows it, and
  only Vector + fresh/COW pages are promoted. Paged Domains materialize only
  after Ready. Physical one-Vector/two-KV base3->4 passes with gather4/scatter8,
  five Ready outputs, exact canonical Ready order/frontier4 continuation/zero
  tails and final resident0. The exact-current eight-cell suite and production
  strict checks pass.
  Signed `1413f72` adds the explicit low-level CUDA source-state policy while
  leaving public/default serving Contiguous. Paged source loading now requires
  `Paged { page_tokens, max_append_tokens }`, B1, and bounded positive policy;
  inventory/runtime append bounds are enforced. Invalid paged/native/bounds
  policy refuses before source IO. The original-HF differential compares
  Contiguous vs Paged full-vocab/all42 at page-1/page/page+1/2page+1.
  The approved managed0.8B/2B cache inputs are now visible on L5; original0.8B
  page4/append4 passes full-vocab/all42 exact at frontiers3,4,5,9.
  Signed `398e446` adds the matching source-real lifecycle target: prelaunch
  cancel, abandoned Ready, cancel-after-Ready discard, page-boundary commits and
  exact all42 restore to pre-boundary/boundary roots, final shutdown.
  Signed `3041457` corrects restore qualification to fresh root/epoch
  publication at the saved frontier. Cold-paged0.8B lifecycle is accepted by
  retained dotlink job `9feb1394...`: exit0,168.08s,
  `contiguous_warmup=false`, exact cancel/abandon/restore/all42/shutdown.
  Signed `e6aac53` removes the warmup/stage scaffolding and leaves the qualifier
  cold-only. Other intermittent null-exit jobs are signalled-Bubblewrap
  infrastructure events, not ZeroGravity failures. Correction: deployed dotlink
  v0.17.3 does not have main's `SharedProcessExit::Signal`; it records
  `ExitStatus::code()==None` for a signalled child, and its sandbox child is
  Bubblewrap. Timeout/cancel/failure use distinct statuses and Completed disarms
  containment before recording. Controlled inner/sandbox-shell SIGKILL paths
  report numeric137, while failure-time cgroup OOM/pids and restart/poll-failure
  evidence are0. A direct no-inner-supervisor cold run still reproduced null exit.
  **Original2B page4/append4 source-real acceptance is now green.** The repaired
  local native-GPU harness executes inside the existing Bubblewrap namespace.
  Dotlink v0.17.4 forensics correct the earlier interpretation: it logs every
  stop it initiates, and the relevant window shows only the explicit
  `job_cancel`; a silent long sleep survived until cancellation. Thus earlier
  SIGKILL9s are outside dotlink stop paths and do not establish a quiet-job
  watchdog or heartbeat requirement. With the model foreground and a heartbeat
  sidecar used only as harness plumbing,
  differential `38c1f321...` exits0 in703.17s with full-vocab/all42 exact at
  3/4/5/9, and cold lifecycle `744f36fd...` exits0 in438.18s with
  `cold_load=true`, exact cancel/abandon/restore/all42/shutdown.
  **19 Nov true in-flight cancellation gate accepted on original0.8B paged B1.**
  The qualification-only launch cut pauses only after the ordinary CUDA flight has
  actually enqueued work and before Ready. Known cancellation then waits for a
  physical status readback and retires the existing event without initializing
  submitted Writes or creating Ready: root/all42 remain exact, Vector/staging/page
  backing stays held until completion, returns to the exact preflight occupancy,
  replay commits successfully and final shutdown is clean. Dropping the same
  submitted future instead preserves the accepted fail-safe path: root binding is
  unchanged, service fenced, one event pending,396 submitted handles plus source
  completion owners quarantined and no pool reuse. Two externally SIGKILLed runs
  before terminal semantics remain incomplete; retained direct known-completion
  and heartbeat-assisted unknown-completion runs both exit0. Heartbeat is optional
  transport plumbing only. **19 Nov explicit high-level selector accepted without
  changing defaults:** public `QwenCudaStatePolicy::{Contiguous,Paged}` is exposed
  only through `ModelLoadRequest::QwenCudaWithStatePolicy`; that historical fixed
  `QwenCuda` Contiguous default is superseded by the21 Nov generic smart-config layer.
  Paged now admits native rows4/8
  through the same Hybrid owner; zero/out-of-context bounds still fail before
  source IO. Native B2/B4/B8 cohort state transport is implemented by reusing
  `OrdinaryCandidateState` gather/body/scatter per lane under one cohort flight.
  Contiguous B8 keeps its private-KV fast path; paged `KvInPlace` uses existing
  per-lane KV append. Focused policy tests, strict CUDA clippy and CUDA-serving
  composition check pass. The compact original0.8B Contiguous-vs-Paged B2/B4/B8
  prefill/decode/all42 cell is terminal-green: exit0 in306.84s, exact state/output
  and clean shutdown; two earlier external-SIGKILL attempts remain incomplete only.
  Public SDK paged serving is also terminal-green:8 concurrent page-boundary
  requests,2 outputs, native B8 observed for both Contiguous/Paged, exact token IDs,
  clean shutdown in340.78s. **Paged HTTP is now terminal-green** under the explicit
  child-private-net wrapper accepted by `4688cba`: the same8 concurrent page-boundary
  workload observes native B8 for Contiguous/Paged, exact token IDs and clean
  shutdown in358.07s. Strict test-target Clippy passes. Direct shared-net L5 still
  refuses `--require-private-network`; no isolation was weakened. Fresh matched-vLLM
  timing remains open because no local vLLM runtime is present and retained C8 data
  is not this workload. Full-gate composition found and fixed one generic
  `cuda-native` import boundary for shared hybrid inventory; targeted production
  `cuda-native` now checks cleanly. The warmed monolithic rerun was externally
  SIGKILLed later during ordinary-Qwen feature compilation with no diagnostic and
  remains incomplete. Matched-vLLM rerun is blocked by the retained pinned layer
  store no longer exposing the exact image ID to Podman from this connector; exact
  HF source remains intact and no reconstruction was attempted. **Prefix fork/COW
  substrate now passes physically:** fresh session, independent root, no replay,
  paged partial-tail3->4 COW, exact full logits/all42, immutable cached snapshot,
  clean shutdown in179.13s. **Bounded semantic prefix lookup/eviction is now
  implemented** in the shared engine with exact grouped compatibility, exact units,
  greatest-prefix/newest-tie lookup, duplicate refresh, deterministic FIFO eviction
  and explicit entry/weight caps; immutable payloads are `Arc`-shared and lookup
  allocates nothing. Two focused tests, strict engine Clippy and CUDA composition
  pass. **Scoped worker hit/miss is now accepted.** A validated nonzero
  `PrefixSharingScope` travels beside the queued request; ordinary `request_text`
  remains isolated and explicit `request_text_scoped` opts in. Generic worker restore
  verifies its cursor against actual executor frontier and caches only already-
  committed state-only prompt roots. Qwen owns a paged-only model-local bounded cache;
  contiguous state is unaffected. Physical0.8B page4/max_append64 prompt65 produces
  scheduler model-token deltas65 warm /1 same-scope /65 different-scope with exact
  output ID and clean shutdown in172.98s. The first run exposed and fixed retirement
  ordering by clearing cache snapshots before resident shutdown. **Trusted HTTP
  scoped hit/miss is now accepted:** `ServerBuilder::prefix_sharing_scope` supplies
  one fixed optional scope from the embedding application; no request field/header
  can set it, and unaware services reject scoped admission. Physical0.8B
  page4/max_append64 prompt65 over HTTP records scheduler model-token deltas65 warm /
  1 same scope7 /65 second-server scope8, exact output ID and clean shutdown in
 171.97s.7/7 server tests, strict serving Clippy and CUDA-serving composition pass.
  **Bounded live-snapshot eviction/cache invalidation is now accepted:** trusted
  `invalidate_prefix_scope` removes only currently retained entries for one scope and
  returns exact entry/weight totals; it does not cancel already-admitted work. Safe
  stale-scope handling is stop/drain admission, then invalidate; server lifecycle/
  scope switching alone does not purge.
  Qwen cache count=`2*active`, weight=`active*context`. Physical0.8B active1 proves
  FIFO prefix64 oldest miss/newer hit, purge2/128 + invalidated-scope miss, and512-token
  retained-weight pressure where prefix320 hits but prefix256 was evicted; final
  purge2/448, repeated purge0, clean shutdown in179.12s. Actual resident page-pool
  pressure is now qualified too: original0.8B page4/max_append64 cached prefix64 plus
 5952 externally held real pages fills6144/6144; the next tail returns prelaunch
  Capacity with unchanged root and no vector/staging leak, then exact full-logit
  recovery after release with all pages idle at shutdown in168.51s. One startup
  SIGTERM attempt remains incomplete only. Minimal Qwen diagnostics expose current
  prefix-cache occupancy/bounds and paged-pool allocated/idle/occupied/max/page bytes;
  no cumulative hot-path counters. Host/device OOM is not claimed. Physical overlap
  remains behind event/lease and independent-root gates.
  **Fresh overlap review checkpoint:** do not widen worker scheduling yet.
  `PhysicalQueue` is still single-active per physical card, `ResidentSubmission`
  completion is tied to trusted readback/physical retirement, and Qwen CUDA is pinned
  to one logical stream; more runnable work would therefore not establish physical
  overlap. The lower CUDA substrate now has a same-service fresh secondary stream and
  non-clone actor-owned event. Physical L5 proof records primary+secondary events
  before either wait on disjoint8MiB buffers; secondary was still not Ready on first
  query and both readbacks were exact (`P12_CUDA_SECONDARY_STREAM_EVENT_PASS`). This
  is explicitly a prerequisite, not a throughput/TTFT/ITL or prefill/decode overlap
  claim. **Resident event/lease in-flight ownership is now accepted:** one armed
  `ResidentSubmission` and one exact CUDA event stay coupled until explicit resolution.
  Known completion still requires original readback/validation before Ready;
  cancellation retires after event completion with writes uninitialized; unresolved
  drop fences/quarantines and retains the attached completion owner. Physical marker:
  `P12_CUDA_RESIDENT_INFLIGHT_EVENT_PASS ... queue_width_unchanged=true`.
  **Bounded multi-flight substrate is now accepted:** configurable active-ID set in
  `PhysicalQueue`, production registry still width1, and shared first-Submitted/
  last-Ready accounting over one prepaid model envelope. Existing event-ledger access
  admission remains authoritative. Physical bounded2 dual resident flights on distinct
  CUDA streams/outputs retire in reverse order with exact8MiB readbacks and reusable
  service (`P12_CUDA_RESIDENT_DUAL_FLIGHT_PASS`). Real Qwen/source feedback is now in:
  existing public B8 SDK,8 concurrent original0.8B,48+3, one warm then measured wave.
  Exact native B8 passes, but steady contiguous is4888.231ms/4.910 output tok/s and
  paged5080.588ms/4.724 tok/s. Mean first-token commits are4523ms/4567ms respectively,
  so prefill dominates; decode is ~44 tok/s contiguous and ~31-32 tok/s paged. The
  immediate bottleneck is not queue concurrency **or weight streaming**. Revalidation
  proves active8/context512 remains fully resident:18-root total2,076,877,813B plus B8
  runtime reserve still fits the4.5GiB provider envelope. The generic prefill cohort
  shares projections/stateless RMS but serializes the remaining stateful operators by
  lane; decode already has cached GDN batching and one-token B4/B8 attention. The
  stateless QK-RMS/gate/multiply/SiLU prefill lowering is retained: exact warm48+3 B8
  improved4888.231→4696.591ms contiguous (~3.9%) and5080.588→4907.715ms paged (~3.4%)
  versus the retained no-extension baseline. The historical captured engine
  is fixed B4/47 and qualification-only, so it is not a clean serving fallback. Next
  multi-token attention is now a reusable shared primitive and is wired into equal-row
  B4/B8 prefill groups; the warm48+3 wave stayed exact but TTFT was effectively flat
  (4696.591→4701.433ms contiguous;4907.715→5022.809ms paged), so attention is not the
  dominant remaining cost. Shared multi-token GDN prefill is now accepted: generic
  sequence-aware GDN geometry/workspace plus typed private-root import/export drives one
  B4/B8 cohort runtime over packed activations. Exact warm48+3 B8 moved4701.433→1007.301ms
  contiguous and5022.809→1160.106ms paged in the default unoptimized test profile.
  That profile is not a serving-performance baseline. The same commit/existing cell
  rebuilt non-LTO/opt1/codegen64 is183.932ms/130.483 output tok/s contiguous and
  242.488ms/98.974 paged, with exact tokens/native B8. This already clears the retained
  historical eager-vLLM B8 72.20 tok/s short-wave baseline on contiguous. Future perf
  feedback must use a matched optimized host profile. Continuous refill/regroup now has
  real public-SDK feedback too: active8/native8 with4 short +4 long survivors +4 queued
  rows exposed and fixed a reusable band-layout defect. Width8 cohort storage now retains
  exact B4 and B8 GDN ABI descriptors while sharing one max-width physical scratch arena;
  legal B4 fallback no longer binds B8 extents. Warm refill passed with `{4,8}` on every
  survivor/queued row, demonstrating B8→B4→refill→B8 regrouping. Opt1 goodput for68
  generated tokens:178.769 tok/s contiguous,136.488 paged. The first matched paged-gap
  optimization now removes host-zero allocation/H2D from paged KV staging and fresh-page
  initialization by reusing the bounded pinned device-side word-zero primitive. The same
  optimized8x48+3 SDK cell remains exact/native B8 and measures184.409ms/130.145 output
  tok/s contiguous versus205.724ms/116.661 paged, improving paged from the retained
 242.488ms/98.974 without moving contiguous materially; first-token commits are
 133.988/133.531ms. Physical zero work is now counted as dispatches, including Hybrid
  scatter accounting. The next shared transport slice now collapses per-page KV
  gather copies with a fixed15-page-pair/2-destination pinned ABI under the existing
 32-pointer ceiling; larger prefixes chunk through the same runtime-scalar kernel. The
 48-token/page4 workload therefore gathers12 key/value pages together instead of issuing
 24 page-copy launches per KV domain. The same matched cell passes exact/native B8 at
 176.800ms/135.746 tok/s contiguous and182.505ms/131.504 paged, leaving ~3.2%
  matched wall-time overhead. The final paired gather now also zero-fills the inactive
  staging tail when the bounded span permits it, eliminating the remaining two staging
  zero launches for this cell while preserving the explicit fallback for oversized or
  empty-prefix cases. The same matched cell passes at177.467ms/135.236 tok/s contiguous
  and180.520ms/132.949 paged, only ~1.7% overhead. The production refill shape was
  then rerun on unchanged `e72030c`:4 one-token +4 eight-token survivors +4 queued
  eight-token requests,68 generated tokens, matched opt1/codegen64/non-LTO. It passes
  at400.383ms/169.837 output tok/s contiguous and422.572ms/160.919 paged (~5.5%
  wall-time overhead), materially improving the retained old paged136.488 tok/s result.
  A device-scatter append-copy+tail-zero fusion was measured at421.159ms/161.459 paged,
  only ~0.3% faster than accepted source, and was removed rather than retaining another
  kernel path. The temporary refill probe was removed too. Fresh vLLM remains
  unavailable and is now explicitly owner-deferred. The admitted CUDA context ladder has
  now advanced through **4K,8K and16K on both0.8B and2B public SDK serving**:
  context-2 prompt +2 output, exact replay on a new session, exact GPU producer frontiers
  and clean shutdown. The retained qualifier is current-path capability evidence and
  does not substitute for the missing independent all42 populated archive. The first
  0.8B16K attempt was externally SIGKILLed during Rust compilation before test entry;
  clean residue/GPU/kernel checks plus a cached retry pass make that an infrastructure
  event, not a model result.2B16K passes too. The32K slice then invalidated the old
  admission assumption rather than producing a serving pass: the retained qualifier now
  accepts32768;0.8B32K was externally SIGKILLed twice soon after test entry, while2B32K
  public model load succeeded and the real qualifier ran~230s before external SIGKILL.
  Clean residue/GPU/kernel checks followed each termination. The old2B32K refusal came
  from the pre-streaming resident-weight calculation; shared source admission has had
  streamed-weight fallback since `d16f096`. Current32K storage is now closed from
  the loader's exact shared preflight:0.8B Resident total=3,427,684,813B;2B Streamed
  total=1,925,110,221B. The external SIGKILL also reproduces twice during compile-only
  current-source `cargo test --no-run`, before test entry, with no dotlink-cgroup
  OOM/CPU/pids-limit event and idle GPU. Do not force a refusal, add another context
  fixture, or retry-loop32K. Two later direct trace runs on the exact already-built
  optimized0.8B32K public-SDK binary produced one full pass and one external kill:
  run1 completed in185.18s with exact replay, independent sessions, exact producer
  frontiers and clean shutdown; run2 received `SIGKILL from outside` at~80.7s after
  >60s execution. So0.8B32K serving capability is now positively established once, but
  the old external-run reliability issue no longer obscures2B32K. Fresh matched optimized
  contiguous reruns stay alive normally and reproducibly hit the retained SDK's600s
  first-response timeout at~616–617s total, with no SIGKILL. Simple source-placement
  experiments (partial residency, state-path-first pack ordering, larger serial page
  through16MiB) did not materially improve that boundary. The actual fix is explicit
  paged-state admission with physically reachable COW-page pricing: it preserves the same
  four logical lifecycle roots while keeping all2B32K weights resident. Same32K capacity,
  1024-token public A/B is283.22s contiguous-streamed vs28.56s paged-resident (~9.9x),
  and the retained full32766-token paged run passes in224.80s execution/260.34s wall with
  exact replay/frontiers and clean shutdown. Canonical `QwenCuda` now runs Enabled smart
  config and jointly resolves state representation + native cohort width from exact current
  admission: resident weights first, then widest qualified B8/B4 cohort, then Contiguous
  as a tie-break. User values still win per knob under Enabled. The existing active8 SDK
  cell with native width unspecified Auto-selects8 and physically publishes `{8}` for both
  Contiguous and user-Paged halves at135.979/133.004 tok/s. No benchmark result
  from the earlier killed
  short2B B8 attempt is retained; do not return to residual paged micro-tuning.
- [x] A clean dynamic-prefill grouping candidate was measured and rejected from the
  current selector rather than discarded globally. For the already-compatible mixed
  native-B8 row pattern
  [49,48,49,48,49,48,49,48], the candidate clustered private physical lanes by row
  count while preserving scheduler/publication order, then reused the existing B4
  attention kernel for equal-row quartets with per-lane leftovers. It added no allocation
  or new kernel and stayed singleton-exact/native-B8, but the matched measured wave moved
  from299.985ms on current source to324.231ms and313.585ms on two candidate runs
  (~8.1%/~4.5% slower). The Qwen-specific wiring/probe was removed, while the reusable
  fixed-width regroup implementation is retained dormant for cross-model A/B. Do not
  select it for this .8B cell merely to reduce attention launches; measure it separately
  on Qwen2B/27B, Gemma4 or other eligible shapes. The later21 Nov restoration sweep
  generalizes that rule to historical CUDA experiments: reusable physical mechanics are
  dormant candidate components, while old serving selectors/runners remain removed.
  Cross-model A/B can now reuse the retained lane regroup, transport, GEMM,
  recurrent-transpose and GDN-occupancy implementations without changing production
  routing.
- [ ] Run profile-matched batching/paging/prefix-hit/overlap ablations and genuine
  pinned-vLLM comparisons: established short C1/2/4/8 first, then qualified long
  contexts. Record quality/full-state acceptance, true ITL/TTFT tails, committed
  SLO-goodput, offered/rejected/canceled work, fairness, actual dispatch/copy
  counts and physical memory/fragmentation. Preserve old-profile regressions;
  code presence or fewer launches cannot close serving/performance parity.

### Resumed correctness-first continuation — 21 Oct

- Latest owner order: .8B/2B genuine vLLM whole-model/source/state parity,
  then benchmarks, then qwen:27b. Actual timing is held until parity closes.
- All4 original short-profile policy/quality preflights complete, including2B
  ragged. Original owners/cgroups/cleanup validate; IDs/text/usage still differ.
  Numerical equivalence and functional-quality parity remain unqualified.
- ROOT executed12 runner fault tests and5 aggregation fault tests: PASS.
  Timed C1/2/4/8 matrix remains unexecuted; no new concurrent speed,
  SLO-goodput or hardware-count claim. Existing87e1 GGUF profile inputs do not
  establish equivalence with the new HF CUDA correctness profile.
- Native MLP and activation leaves pass565248/247296BF16 words. Complete
  connectedlayer0 fivephases now PASS4071072BF16+2171024F32 exact with actual
  computedcache and separatecarriedresidual/sourceWunchanged/host0. Leaf
  cancel/pressure/unknown and4whole-blockfaults pass. Whole-model/
  all42state/serving parity remain open; timings held and27B not started.
- ROOT checklist.
  Rebind any future benchmark to its actual accepted source/profile/binary;
  preserve paused SiLU work. No new unit merged or committed.

- [ ] **P12 ordered SiLU integration:** private CUDA B1/B2/B4/B8 operator
  passes204 physical old-GPU/CPU differential cases,171562710 exact bit
  comparisons and five fresh failure/abandonment processes. All17 intermediate
  checkpoints, status, canaries and original lease/quarantine ownership pass.
  Independent source review and candidate CUDA/Vulkan/default strict checks
  plus two row-partition tests pass. Candidate library, qualifier, server,
  worker and HTTP release artifacts compile; the exact-source diagnostic
  file-transport unit passes. Paused at the owner's request before starting
  the prepared60-case physical matrix. Full-model integration remains unaccepted:
  complete PTX/loaded-code witnesses, model/StateRoot/serving regressions, both
  original release parity routes, isolated full gate and fresh timing/count
  comparisons remain pending. Existing truncated PTX dump filenames overwrite
  specializations; retain that failed evidence and qualify a collision-safe
  diagnostic before claiming complete instruction coverage.

- [ ] **Stock2B loader and matched benchmark:** genuine pinned stock2B
  V4 plain/observed loader and independent comparison now pass: all335
  stored tensors inventoried, exact15 MTP exclusions and320 backbone roles;
  both complete vocabularies,496640 native BF16 logit words, remain exact.
  Source/runtime and owned process/group/container/EOF cleanup pass; retain
  the original V3 observer refusal. Both model loaders are prerequisites,
  not cross-engine/full42/default-graph or throughput qualification.
  Actual0.8B eager HTTP policy passes for both providers: identical47 prompt
  IDs, original Rust tokenizer, effective greedy/EOS settings, observed
  cgroup12GiB/swap0/CPU4 caps and authenticated GPU process membership.
  Original owned cleanup closes. Podman unresolved HPIDs establish no
  ownership; every sampled GPU PID must match the numeric owned subset.
  Generated IDs differ under the declared activation/cast profiles. Actual
  0.8B full-output quality covers seven prompts; quality equivalence remains
  unqualified. First unprofiled eager/cold-process/solo comparison completes
  all eight ABBA/BAAB samples: four requests/32 raw tokens per provider.
  Median TTFT13.400s native versus1.561s stock; stock is faster here.
  Cold-process means first request after readiness, not storage-cache cold
  or complete startup latency. Both providers are internally stable, but
  cross-engine IDs/text/usage differ. One stock sample coalesces delivery;
  individual-token ITL and source-correct SLO-goodput remain unqualified.
  The2B eager/cold-process/solo run also completes all eight samples:
  four requests/32 tokens per provider, identical raw IDs/output hashes/
  usage/finish on that one prompt. Median TTFT14.540s native versus1.562s
  stock; all samples have individual token delivery, native ITL p95
  0.186–0.199s versus stock0.026–0.030s. Seven-prompt2B quality remains
  unqualified despite five matching full texts; this prompt establishes no
  numerical equivalence. Finish default-route, warm/concurrent workloads
  and physical counts;
  this bounded observation does not establish numerical or serving parity.

- [ ] **Production CUDA graph admission:** signed `5bf440d` first made the
  graph identity/pin/replay/owner substrate available to production `cuda-native`
  without selecting it. Signed `db7be60` now adds explicit opaque graph-resource
  admission through the **same** resident ledger/provider envelope used by managed
  buffers and other foreign driver resources; no second ResourceArbiter domain was
  added. The policy reserve is deliberately labeled policy, not measured CUDA
  internals:64KiB control + one4KiB page per prepaid source-dispatch slot + Rust
  graph/receipt/lease-access-vector metadata. It is reserved before `graph_prepare`,
  can grow only before capture starts, must cover the captured dispatch count,
  travels with CaptureWindow/CapturedResidentGraph/quarantine owners, and releases
  only after the existing trusted retirement path. Capture and retirement queue
  work declare that already-prepaid footprint as `AllocationClass::Other`; the
  physical queue remains scheduling-only and never charges the global envelope
  twice. Actual CUDA driver graph bytes/node enumeration remain **unqualified**.
- [x] Graph resource host/compile gates for `db7be60`: plain production `cuda`
  remains graph-free; historical `qualification,cuda` and production
  `cuda-native` share the graph substrate. Production `cuda-cublas` and
  qualification+`cuda-cublas` strict Clippy pass, real
  `zerogravity --features qwen35-cuda` and qualifier feature-union checks pass,
  graph policy1 + topology/identity3 host tests pass, and existing opaque-resource
  ownership tests pass7 foreign-charge +3 detached-budget cases including
  shared-cap concurrency and poison/fence retention. External
  `ResidentModel::capture_*` / `prepare_graph_*` remain qualification-only and
  ordinary serving still constructs only `FusedExecution::Native`.
- [x] Signed `6a5c610` closes the physical CUDA compiler blocker and accepts
  the prepaid graph charge on the RTX3060. The original generic poison was
  localized to `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`: non-persistent C++ NVRTC
  emitted CUDA13.4 PTX newer than the installed driver accepted. Non-persistent
  compilation now emits exact-SM cubin/SASS; persistent compilation still emits
  and caches PTX. The finite compiler owner no longer treats an unrelated CubeCL
  environment-generation bump as module uncertainty; every new compilation still
  revalidates its captured SDK/include configuration, finite cumulative accounting
  remains intact, and sticky poison now preserves the first concrete cause.
- [x] Exact original0.8B B2 graph qualification passes physically:
  warm launches `[3725,3725]`, captured body3632 launch sites, outside93 per
  replay, six graph host enqueues,14,900 committed kernels, full248320 logits and
  all42 state domains exact. Signed `f1ce532` extends retained graph metadata
  from bare leases to exact `(ResidentLease, DeviceAccess)` authority, making the
  current conservative policy charge **15,356,224 bytes** with32,768 bytes of
  owned lease/access-vector metadata. The resident foreign-byte ledger must equal
  that charge while the graph is live, live charge owners must remain retained,
  and foreign bytes must be0 immediately after trusted `graph.retire()`.
  Graph-band release then reclaims additional batch storage, final ResourceArbiter
  reserved bytes are0 and the RTX3060 returns to41MiB.
- [~] One later repeat observed a transient post-capture total resident-byte
  mismatch of exactly15,339,840 bytes with pending_events=0 and an empty physical
  queue. The run failed closed before replay. The condition did **not** reproduce
  in four consecutive subsequent physical runs; all four returned41MiB and the
  final strengthened run explicitly proved charge-retained-while-live=true and
  charge-released-on-retire=true. Do not weaken the idle invariant. If it recurs,
  the `81b7c71` witness reports warm/steady foreign bytes, graph resource bytes,
  charge count and Arc strong counts so the actual ownership boundary can be
  localized. CUDA driver-internal graph bytes/node enumeration remain unqualified.
  This is correctness/lifetime qualification only, not graph performance or
  production serving selection.
- [x] Signed `f1ce532` closes the same-card external storage/event-authority
  seam without selecting graph serving. Capture retains the exact internal
  `(ResidentLease, DeviceAccess)` set; before every replay the graph is attached
  as a completion owner and the armed resident flight must prove those exact
  allocations with compatible access authority. Thus a sibling event or replaced
  storage cannot authorize an otherwise-valid graph merely because geometry and
  graph generation still match. Production + qualification strict Clippy, real
  `qwen35-cuda` checks, graph policy/topology/resource ownership tests and the
  physical original0.8B B2 graph qualifier pass.
- [x] Signed `9d6613c` integrates the private production selector without enabling
  public graph serving. `FusedExecution::Production` resolves only under the existing
  allocation+workspace ownership boundary: an exact compatible live workspace cache
  becomes `Graph`; cold/spent/no-live-cache, device-token and incompatible typed
  profiles remain pre-enqueue Native misses; runtime identity/lifecycle drift is an
  error; an unresolved selector or graph replay failure never retries Native. The
  existing graph/program/storage/access/resource validation remains authoritative.
  Physical original0.8B B2 qualification proves one compatible selector replay,
  incompatible Logits->StateOnly Native fallback with zero graph replay/retirement,
  unchanged roots/state, retained15,356,224-byte graph charge, explicit retirement,
  fresh-workspace recapture, trusted B2->B4 replacement and final reserved0/41MiB.
- [x] Signed `599cb28` closes matched production-selector timing through B4/B8
  without rerunning the already accepted wide-graph arithmetic/state suite. Same
  process/model/workspace/full-logit readback, 4 AB/BA warm pairs +12 samples/path:
  B2 Native mean273,933us / median267,847us vs Graph264,881/263,238
  (~3.30%/~1.72%); B4 273,801/273,910 vs270,766/270,805
  (~1.11%/~1.13%); B8 362,559/360,951 vs359,915/359,649
  (~0.73%/~0.36%). Exact graph replay deltas are12; B2/B4/B8 retained policy charges
  are15,356,224/15,405,376/15,458,624 bytes; trusted retirement and final
  reserved0/41MiB pass. Earlier direct B4/B8 invocations that disappeared without a
  Rust result remain incomplete; supervised in-namespace reruns passed. The gain
  shrinks with useful width and does **not** justify enabling public graph serving,
  so ordinary serving stays `FusedExecution::Native`. Keep the private graph
  cache/selector as a reusable qualified capability for materially different future
  graph regions. CUDA driver-internal graph bytes/node enumeration remain unqualified.

- [x] **P12 prefix scheduling performance:** warm native-prefix evidence remains
  accepted for both models and the missing reconstructed cold-process cells now
  close for both original sources. Exact historical providers are `d0a6084`
  (max32-prefix) and `f788929` (native teacher-prefix); both are rebuilt under the
  current toolchain with the same benchmark-only exact-SM NVRTC cubin/SASS
  compatibility behavior matching later accepted `6a5c610`. Compiler persistence
  is preconditioned symmetrically; every measured sample is still a fresh process
  with no request warmup. Reconstructed source-real 8-request ABBA completes
  32/32 requests/model with exact token IDs/output hashes/reported completion
  usage/finish and zero timeout/refusal/failure/cancel/discard. 0.8B mean
  wave 17.4307s->15.4529s (-11.35%), TTFT p95 15.0368s->14.9527s and
  delivery-ITL p95 0.8188s->0.7804s. 2B mean wave 29.5280s->25.0937s
  (-15.02%), reported output rate 2.1693->2.5512tok/s (+17.60%) and
  delivery-ITL p95 1.5598s->1.3234s (-15.15%), while TTFT p95 **regresses**
  23.1625s->23.8931s (+3.15%). 2B old samples consistently execute
  B2/B4/B8=3/1/6 batches; new samples14/11/17. Earlier rebuilt-old 2B scopes that
  disappeared during first GPU work remain incomplete cold compiler-preconditioning
  attempts, not runtime failures: staged C1, B2, exact B4 and exact B8 physical
  diagnostics subsequently pass, including two B8 batches/16 rows, <=3261MiB
  observed device use, zero cgroup OOM events, and final 41MiB; the exact ragged
  old workload then passes before measurement. The original frozen binaries and
  workload file are gone, so these are reconstructed diagnostics from retained
  `f788929` HTTP prompts, not byte-identical reruns and not a vLLM/source-correct
  goodput claim. Genuine equivalent-source vLLM comparison remains open.

- [ ] **P12 fused continuous GPU serving:** extend the accepted CUDA B2/B4/B8
  HTTP path with paged hybrid KV/recurrent cache, physically safe
  prefill/decode overlap and fairness. Unequal decode frontiers and
  compatible refill are accepted within the B7 source/context scope.
  Extend full-logit/StateRoot qualification to other advertised trained
  profiles/backends and full GPU prefill. Measure actual p50/p95 TTFT,
  true token ITL, committed SLO-goodput, fairness, memory and physical
  dispatch counts against genuine pinned vLLM V1 with equivalent
  source/quant/tokenizer/hardware, cold/warm conditions and caps.
  Local release smoke and fewer launches do not qualify performance.
  Separate native0.8B B2 CUPTI diagnostic records64328 actual kernels and
  64328 successful direct launch calls, zero dropped records and exact source
  counter delta; plain/observed complete outputs and owned retirement match.
  A fresh accepted-baseline0.8B canonical C1 diagnostic also validates all
  four native/stock plain/observed processes:236270 actual native kernels
  and direct launches equal the source delta, zero dropped records/errors;
  exact provider-internal outputs and original owned retirement pass.
  Stock public profiler records9318 kernel activities/8810 host launches,
  but its losslessness/all-process coverage remains unverified. Independent
  validators and ROOT/peer metadata reviews pass. These observations qualify
  the native windows only; complete matched hardware counts, profiler device
  allocation admission, source-correct goodput and profiled timing remain
  unqualified. Equivalent default-route/warm/concurrent vLLM timing stays open.

- [ ] Connect accepted core `ContextOwner`/`ContextReader` snapshot
  capability to the real router's authenticated session/turn frontier:
  source-scoped application/shared grants, per-application and per-tenant
  ownership, immutable complete context records, explicit ON/OFF context
  selection, short-lock optimistic source epochs and cancel/revoke
  invalidation. Recheck `require_fresh` at TaskCoordinator delivery and
  bind source/graph generations to model/media StateRoot publication.
  DecisionAdapter is a typed callback boundary, not trained NanoJev
  logits or actual ASR context support. Cross-session/host source sync,
  bounded CPU staging and QoS, media quality A/B and revocation/stream
  cancellation remain open.

- [ ] One router must snapshot each enabled, source-granted context
  stream at the declared turn/graph epoch before live ASR. Default only
  committed user/assistant session content; explicitly selected tool
  call/result, application-owned system/developer prompts and authorized
  shared/cross-user records are eligible. Strict source ownership and
  requested grants, not a blanket category blacklist, govern access.
  No same-turn LLM feedback loop or unauthorized sources/tenants, raw
  unowned KV pointers or tool-secret leaks. The ON/OFF toggle leaves
  typed graph topology stable; OFF performs no retrieval. Bound
  configurable 4KiB..1MiB plus physical admission, ordered filters,
  typed decision models, credit/backpressure, stale ACKs and source-real
  accuracy/consent tests before live mode.

- [ ] Make YAML/repeatable-flag compiled pipeline configs a first-class
  source-bound router input: many model IDs, many typed component DAGs,
  many explicit protocol/route bindings within ONE process; one model
  can serve standalone chat and ASR→diarization→LLM→TTS. Preserve
  direct one-model CLI execution with no config requirement. Current
  pipeline check is pure scaffolding; implement model residency,
  admission, TaskCoordinator execution, generation/hot reload and
  authenticated OpenAI/SSE/WebSocket/WebRTC transport, then enable
  pipeline run/serve only after source/physical tests.
- [ ] Distinguish model-trained MTP weights and Qwen Flash-Next
  learned n-gram embedding bank from runtime n-gram/suffix
  speculative decoding (no extra source required). Verify
  accept/reject and complete rollback/grammar RNG across
  QSA/GDN/MoE before any speed claim.

- [ ] Implement canonical TaskRequest/coordinator workers and CLI/SDK/API integration, model routing/residency lifecycle, explicit supported OpenAI/Anthropic interfaces, streaming/tools/reasoning/schema/sampling and truthful capabilities.
- [ ] Enforce separate API/tenant payload, queued-prefill/residency and physical active-step admission; bounded overload, cancellation, disconnect, stale epochs and output backpressure.
- [ ] Add real compatible continuous/grouped batches, aged chunked prefill, decode/media fairness and finite joint batch/draft/expert/kernel/placement plans; no per-token catalog/JSON/global-lock work.
- [ ] Finish Qwen basics before optimizations; enumerate the complete pinned llama.cpp/vLLM union, public and internal surfaces. Preserve 105 provisional groups/145 document seeds and CLI/API frontiers as unreviewed inputs, not exhaustive parity.
- [ ] Implement every applicable sampler/logits-processor/RNG/logprob/grammar/tool/stop/reasoning composition and its independently verified outputs.
- [ ] Qualify target-authoritative MTP, draft model, n-gram/suffix, EAGLE, DFlash/DFlash2, DSpark and related registered strategies; DSpark2 exact primary source/version remains unresolved.
- [ ] Test all accepted-prefix lengths, target-distribution correction, target/draft RNG/grammar ownership, full KV/recurrent/index/media rollback, physical branch admission and authentic cancellation/quarantine.
- [ ] Jointly benchmark material combinations, adaptive depth/backoff and all offered/rejected/canceled work: committed SLO-goodput, TTFT/ITL tails, fairness, memory and energy versus equivalent pinned vLLM/V1/Omni.
- [ ] Preserve zero untriaged frontier/disposition requirements before any full-parity claim; synthetic acceptance, fewer launches and competitor measurements do not establish local parity or speed.
~~~~~

### Supplemental explicit pending markers

These are the explicit unchecked, active or blocked list markers outside the
copied Uncommitted blocks in the owning TODOs and live (non-archive)
plan specifications. Each file is linked with its original line references;
read the full source for context, indented continuations, conditions and
historical supersession. Markers in illustrative snippets are not instructions.
All other narrative requirements remain in the complete source inventory,
not omitted merely because they lack checkbox syntax.

#### [.agents/plans/FULL_IMPLEMENTATION_PLAN.md](../plans/FULL_IMPLEMENTATION_PLAN.md)

~~~~~text
L365: - [ ] Reconcile model/source/format/codec/task registration and crate boundaries
L370: - [ ] Preserve one authoritative source-bound `ModelProgram` / `ForwardPlan`
L376: - [ ] Complete the existing `RegionExecutionProvider` / `PreparedExecutable`
L381: - [ ] Separate cold policy from physical capability: explicit backend,
L424: - [ ] Generalize only proven shared mathematical contracts: keep the dense
L440: - [ ] Make borrowed device views and external execution/completion integration
L446: - [ ] Keep provider features independently optional. Native execution and all
L453: - [ ] Complete shared source acquisition/import/cache, verified shard/index
L459: - [ ] Preserve one catalog/SDK source-lifecycle authority, transactional cache
L464: - [ ] Consolidate pre-Client fit/admission, stable device identity and source
L473: - [ ] Close shared physical backing/range identity, original leases,
L478: - [ ] Complete the common independent session-state and candidate-publication
L484: - [ ] Implement the [elastic context and residency contract](memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md):
L498: - [ ] Complete shared resident/paged/streamed tensor materialization and
L502: - [ ] Finish model-neutral invocation/cohort, fair worker, batching/refill,
L506: - [ ] Preserve typed media ports/clocks, realtime lanes and remote placement/
L512: - [ ] Complete public Rust SDK and standalone serving library contracts;
L522: - [ ] Close remaining applicable architecture/feature/test-boundary debt.
L528: - [ ] Expose a common effective configuration, capabilities, resource
L1033: - [ ] Extend fresh paired coverage as optimized source/regions land;
L1036: - [ ] Native row-wise and attention regions: eliminate unnecessary intermediate
L1042: - [ ] Use rocBLAS/hipBLASLt for dense products, appropriate CK, MIOpen and
L1047: - [ ] Improve genuine shared prefill, independent stateful cohort work,
L1051: - [ ] Scale native resident and streamed weights, long context, real
L1056: - [ ] Close the matched performance acceptance below on the required feasible
L1071: - [ ] Revalidate actual current NVIDIA source paths before performance claims.
L1075: - [ ] Promote the existing owned cuBLAS/cuBLASLt dense adapter into ordinary
L1079: - [ ] Reuse ROCm phase's mathematical regions and native execution improvements;
L1085: - [ ] Run matched optimized vLLM through the same public serving campaign on
L1097: - [ ] Reuse shared typed operations, region/shape contracts and device
L1101: - [ ] Evaluate mature ggml Vulkan cooperative-matrix GEMM implementations,
L1107: - [ ] Compare real model latency, throughput, memory and quality against
L1136: - [ ] MIGraphX on HIP: lower native semantic regions through programmatic
L1141: - [ ] TensorRT on CUDA: lower native semantic regions through programmatic
L1146: - [ ] IREE: evaluate compiler/HAL interop on supported device targets, in
L1149: - [ ] Optional graph import: authenticate ONNX graphs and external weights;
L1157: - [ ] Native/compiled selection happens at admitted preparation, with source,
L1162: - [ ] Preserve one engine, state authority, resource fabric and model/pipeline
~~~~~

#### [.agents/plans/cli-device-routing/TODO.md](../plans/cli-device-routing/TODO.md)

~~~~~text
L793: - [ ] **Syntax equivalence:** canonical/alias/repeated flags normalize identically;
L796: - [ ] **Default config:** present/missing/unreadable/invalid default; absolute,
L799: - [ ] **Config discrimination:** YAML suffix, extensionless explicit --config,
L803: - [ ] **Config/CLI parity:** direct YAML and flags yield equal typed requests;
L807: - [ ] **Precedence/provenance:** CLI scalar wins, alias equals canonical backend,
L811: - [ ] **Path bases:** config-origin source/sidecar/audit paths use selected config
L814: - [ ] **Config safety/entrypoint:** unknown/duplicate fields, expansion/depth/file
L818: - [ ] **Identity:** CUDA/Vulkan aliases of one card count once; AMD discrete and
L821: - [ ] **Forced scope:** CUDA+AMD rejects before allocation/compiler activity;
L824: - [ ] **Full fit:** both vendors fit→NVIDIA; NVIDIA insufficient/occupied and AMD
L827: - [ ] **CPU fallback:** no GPUs, missing GPU build, unqualified GPU model and no
L830: - [ ] **Current pressure:** large total VRAM with low free bytes does not fit;
L833: - [ ] **Accounting:** original leases plus actual backing plus unbacked promises;
L836: - [ ] **UMA:** CPU/GPU/NPU alias one memory domain; cross-device views/transfers
L838: - [ ] **Complete peaks:** weights fit but prefill/KV/output/compiler/native/capture/
L841: - [ ] **Headroom:** percentage/bytes/default/floor/overflow validation; resolved
L845: - [ ] **TOCTOU:** external allocation and concurrent internal admission between
L848: - [ ] **Unsafe preparation/flight:** unknown module load/unload, transfer/capture/
L851: - [ ] **Split feasibility:** largest legal prefix leaves a feasible remainder;
L854: - [ ] **Runtime equivalence:** real full affected logits/tensors, every required
L857: - [ ] **Fairness/lifetime:** overlapping requests/models preserve independent
L860: - [ ] **Diagnostics:** list/dry-run leave model, GPU context/compiler, resource
L864: - [ ] **NPU role, future:** qualified NPU still loses when transfer/verification/
L869: - [ ] **Remote, future:** unknown enrollment, identity/epoch mismatch, denied
L872: - [ ] **Performance:** authorized paired whole-request comparisons, cold/hot
L875: - [ ] **Final assembled gate:** after applicable unit qualification, run
~~~~~

#### [.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)

~~~~~text
L153: - [ ] UX-P-M2 optional richer request and phase inspection beyond the presentation refinement:
~~~~~

#### [.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)

~~~~~text
L781: - [ ] **UX-P4 — finish ergonomics and acceptance:** Unicode wrapping/caret,
~~~~~

#### [.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md](../plans/cpu-gpu-optimization/BACKEND_PARITY.md)

~~~~~text
L108: - [ ] Portable arithmetic assembled integration: existing recorded typed embedding→ordinaryRMS→
L130: - [ ] Whole-model HF and serving profiles on each backend, with full vocabulary,
L142: - [ ] Before any large Vulkan matrix consumer, use the device's effective buffer
L149: - [ ] Product execution/declarative packaging must use a mutually compatible
L154: - [ ] Matched performance after correctness. Existing owner order remains
~~~~~

#### [.agents/plans/cpu-gpu-optimization/TODO.md](../plans/cpu-gpu-optimization/TODO.md)

~~~~~text
L910: - [~] Shared queue checkpoint preserves application-owned HOST admission,
L955: - [~] Direct short-HF route lifetime correction: preliminary tokenizer drops
L965: - [~] CUDA B4 HOST requirement needs correction before fresh acceptance.
L989: - [~] Five-lane source is assembled in MAIN; the final affected batch completes
L1303: - [ ] Assembled .8B host batch: authenticate immutable114-weight cohort once
L1314: - [ ] Native harness passes positive fixtures and rejects all named planted
L1316: - [ ] Reused/ported implementation passes exact/approximate declared-contract,
L1319: - [ ] QTIP-01..14: derived source codec/pack identity, transforms, held-out quality and physical kernel correctness pass independently of original model semantics.
L1320: - [ ] HYB-01..18: exact source routing/draft/tap/mask/reduction and target-authoritative verification pass, including cases where a wrong draft is rejected or deeper drafting slows work.
L1321: - [ ] GFX-01..18: WMMA/LDS caller/shape coverage, driver/compiler numeric gates and coherent-memory physical headroom pass; require matched complete-request gains. See the [50-test register](../../research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md#4-acceptance-register-50-planned-tests-not-implemented).
L1327: - [ ] Complete current15 fresh matched API/HTTP for .8B and2B; ROOT1254 running. Then quiet C1/C4 and C8 only after both rate+wall wins, no hot compiler activity; previous .8B measurements remain historical.
L1328: - [ ] Full assembled check.sh phase gate after CLI/source reconciliation; source12 gate18 remains the last accepted whole gate.
L1334: - [ ] Real current-source qualification remains mandatory before production routing: .8B natural/current-root parity including cached 47→50, physical fault/cancellation/retirement and real-model shutdown, then .8B 512/1K/2K/4K/8K and 16K/32K. Admit 2B contexts only where the exact two-root plan fits.
L1335: - [ ] Current physical blocker: the approved .8B source is now visible at `/home/pvl/.cache/abird/zerogravity/external-baselines/models/Qwen--Qwen3.5-0.8B/2fc06364715b967f1860aea9cf38778875588b17`; its 1,746,942,600-byte safetensor SHA256 is exactly `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. The transient `.agents/runs` native bundle was intentionally purged and no `cuda-kernels.json`/legacy `short-hf-native.json` bundle remains under the repo or user cache. Reacquire/regenerate the qualified native/reference bundle through the maintained capture path; do not restore deleted run directories or substitute another model source.
L1350: - [ ] These are fit/admission results only. Physical correctness, continuation,
L1369: - [ ] Real physical after-launch cancellation/fault and real-model shutdown
L1393: - [ ] Execute both phases serially as soon as the approved .8B safetensor shard
L1420: - [ ] Physical execution is currently blocked by provider identity, not code:
L1547: - [ ] When the approved source tree, pinned native bundle payloads and pinned
~~~~~

#### [.agents/plans/fabric-vnext-transition/TODO.md](../plans/fabric-vnext-transition/TODO.md)

~~~~~text
L538: - [ ] E01 original-HF general Qwen3.5/2B and real 27B; independent fresh47–50/long context CPU/CUDA/HIP/Vulkan.
L539: - [ ] E02 vLLM continuous batching, persistent row slots, temporal prefill, all-domain paged/COW state, goodput; benchmark.
L540: - [ ] E03 shared multi-model residency, replicas and hot reload.
L541: - [ ] E04 true large dense SSD authenticated windows and physical streaming.
L542: - [ ] E05 Gemma4 E2B/26B-A4B/31B complete native qualification, then new families.
L543: - [ ] E06 Q4_K source kernel, Q1/Q2/Q3/NVFP4/EXL3/source derived quant and quality evidence.
L544: - [ ] E07 sparse/QSA/GDN/MLA/Engram/MoE/MTP draft state and expert IO.
L545: - [ ] E08 native ASR/TTS/codec/image/video/duplex and typed task pipelines.
L546: - [ ] E09 NPU/graph/wafer/remote distributed placement and state bridge.
L547: - [ ] E10 calibrated cost/autotune, matched vLLM/llama.cpp task benchmarks and release.
L578: - [ ] Live insertion/replacement, heterogeneous/native shared residency,
L636: - [ ] Broader qualified physical interop; general DAG/media/context,
L708: - [ ] Non-Linux bootstrap and general host-visible GPU/UMA backing
~~~~~

#### [.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)

~~~~~text
L318: - [ ] Compile a standalone Rust program depending ONLY on zerogravity and run a permitted local source/model task end-to-end.
L319: - [ ] Compile a standalone Rust program depending ONLY on zerogravity and embed/start/stop a live API server and submit a request with real emitted events.
L320: - [ ] Separate zerogravity-serving crate builds and integration tests WITHOUT zerogravity-cli or Qwen/Gemma/GPU import.
L321: - [ ] zerogravity-cli depends on zerogravity facade only (and conventional CLI/terminal/logging helpers); no private engine/serving internals.
L322: - [ ] All existing CLI actions have programmatic API equivalent with matching errors, rights and result semantics.
L323: - [ ] Server and direct SDK share loaded immutable model/physical backing and ResourceArbiter; no duplication by alias/listener.
L324: - [ ] Server ingress/reload/shutdown while active sessions run does not change their source/model generation/root unexpectedly.
L325: - [ ] Strict loopback/auth/body/stream conformance; slow/disconnected clients do not leak GPU buffers/HTTP queues.
L326: - [ ] A source-specific novel model executes via HTTP with no model-specific server or CLI branches.
L327: - [ ] Native media/structured task SDK output and server transport share typed event contracts; prepared vs committed vs delivered distinct.
L328: - [ ] CPU-only build requires neither network stack nor GPU compiler and can run without an HTTP daemon.
L329: - [ ] Rustdoc/examples plus crate/features docs show library-first usage before CLI-specific flags.
~~~~~

#### [.agents/plans/fabric-vnext/TODO.md](../plans/fabric-vnext/TODO.md)

~~~~~text
L72: - [ ] Keep this plan set internally linked and consistent with the canonical current handoff and four-file planning spine.
L73: - [ ] Revalidate source-dependent statements against current main before implementation; historical SHAs remain provenance only.
L74: - [ ] Keep the next-agent prompt source-first: read the canonical handoff, current status/traceability, then this plan; do not reconstruct deleted archive snapshots.
L75: - [ ] Later: enforce Cargo acyclic layering including serving→engine and facade→serving and CLI→facade.
L76: - [ ] Later: public zerogravity-only embedded Rust direct run/server examples compile without CLI, with one shared model/ResourceArbiter and exact source states.
L77: - [ ] Later: source/semantic/quality/physical/serving/multimodal/distributed acceptance gates defined in IMPLEMENTATION_AND_ACCEPTANCE.md and original project owners.
L78: - [ ] Later: no vLLM/llama.cpp performance parity claim absent true matched workload/driver/profile/quality evidence.
~~~~~

#### [.agents/plans/memory-and-streaming/TODO.md](../plans/memory-and-streaming/TODO.md)

~~~~~text
L570: - [ ] SSD-01..32: run the [full source/residency suite](../../research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md) for each claimed backing/backend; mock tiers cannot qualify physical IO or trained streaming.
L571: - [ ] SSD-14/15: encoded-but-unsubmitted, queued and captured readers prevent generation-ABA slot reuse through actual GPU completion/cancellation.
L572: - [ ] SSD-21/22/24: mixed Q2/Q4 expert sizes share one byte cap with safe victims and fair progress; hot-cache retention cannot bypass admission.
L573: - [ ] SSD-32: an authorized original trained streamed model matches complete resident logits/StateRoot; measure cold/warm IO, staging, OS headroom and genuine resource lifetime.
~~~~~

#### [.agents/plans/model-acquisition/TODO.md](../plans/model-acquisition/TODO.md)

~~~~~text
L459: - [ ] ACQ-A12: complete the finite provider/loader parity inventory and independently qualify remaining supported paths.
L472: - [ ] Each remaining provider phase requires focused API/CLI/protocol/auth/version/range/offline/fault gates, full frozen isolated check.sh, relevant source validation, actual source-integrity and documentation/dependency/root README checks before signing.
L476: - [ ] Unsupported plans fail closed until qualified: unknown-length required/model-closure files, capped resumable transfers, unqualified external-cache layouts/filesystems and remaining cloud/OCI profiles, legacy-root removal and unmanaged-reader concurrent reclamation remain explicit above. Independent full HTTP trailer validation is unqualified under the documented decoder boundary, rather than a reason these payloads universally refuse. Independent component data grants no additional loader eligibility.
L477: - [ ] Linux local-filesystem semantics are qualified first. HTTP cancellation obeys configured whole-request bounds; old retained attempts consume real quota and arbitrary same-UID mutation remains outside descriptor isolation.
~~~~~

#### [.agents/plans/model-execution/TODO.md](../plans/model-execution/TODO.md)

~~~~~text
L81: - [ ] Phase 3 (ROCm): replace whole reference row-wise/attention
L105: - [ ] Phase 4 (CUDA): connect existing owned cuBLAS/cuBLASLt provider to ordinary
L110: - [ ] Phase 5 (Vulkan): evaluate reusable mature ggml Vulkan cooperative-matrix GEMM
L3703: - [ ] Qualify independently selected NanoJev-like calibrated decision
L3716: - [ ] Real current-source qualification remains mandatory before production routing: .8B natural/current-root parity including cached 47→50, physical fault/cancellation/retirement and real-model shutdown, then .8B 512/1K/2K/4K/8K and 16K/32K. Admit 2B contexts only where the exact two-root plan fits.
L3717: - [ ] Current physical blocker: the approved .8B source is now visible at `/home/pvl/.cache/abird/zerogravity/external-baselines/models/Qwen--Qwen3.5-0.8B/2fc06364715b967f1860aea9cf38778875588b17`; its 1,746,942,600-byte safetensor SHA256 is exactly `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. The transient `.agents/runs` native bundle was intentionally purged and no `cuda-kernels.json`/legacy `short-hf-native.json` bundle remains under the repo or user cache. Reacquire/regenerate the qualified native/reference bundle through the maintained capture path; do not restore deleted run directories or substitute another model source.
L3733: - [ ] These are fit/admission results only. Physical correctness, continuation,
L3752: - [ ] Real physical after-launch cancellation/fault and real-model shutdown
L3768: - [ ] This provides the committed-root comparison surface for the real .8B
L3791: - [ ] Execute both phases serially as soon as the approved .8B safetensor shard
L3820: - [ ] Physical execution is currently blocked by provider identity, not code:
L3947: - [ ] When the approved source tree, pinned native bundle payloads and pinned
L4922: - [ ] X2 remains physically dirty and the blocker is now the host KFD/process-
~~~~~

#### [.agents/plans/multimodal/TODO.md](../plans/multimodal/TODO.md)

~~~~~text
L59: - [ ] MM-D1/MM-01/MM-15: checked rational sample/frame/codec clocks, 44.1/48 kHz to 16/24 kHz and 24000/1001 or 30000/1001 FPS, long-duration remainder, discontinuity, overflow and bounded parser/buffer refusal.
L60: - [ ] MM-D2/MM-02: complete source/processor/codec/license assemblies; wrong conditioner/shape/mask, missing source transform and cross-session mutable leakage refuse before use.
L61: - [ ] MM-D3/MM-03..09: seeded solver/RNG and direct finite decision state, CTC/RNNT/TDT distinction, complete RVQ depth and joint AV commit; interrupted/stale device work never publishes or exposes media.
L62: - [ ] MM-ASR-01..12: actual frontend/window/blank/predictor/duration/language/timestamp/diarization source fixtures; offline-only checkpoint refuses streaming, malicious audio bounded before allocation, sessions isolated.
L63: - [ ] MM-TTS-01..12: non-AR phoneme/duration/vocoder and exact PCM count; incomplete 9/10 RVQ frame unplayable, codec-rate swap refused, overlap/voice generation and duplex/barge-in/state/lease boundaries correct.
L64: - [ ] MM-IMG-01..12: source conditioner/solver/CFG/seed/mask/VAE/color and generation-entrypoint traces; invalid source stage/crop/processor fails, cancel retains old root and unknown physical handles, source/license/hosted status truthful.
L65: - [ ] MM-VID-01..15: temporal VAE/latent crop/frame count, Wan timestep experts, source tile masks/rectangular attention, AV cross-attention/joint clocks, invalid GOP/backpressure, hot reload, cancellation and whole-assembly admission.
L66: - [ ] MM-DEC-01..06: finite and joint schema head options/order/null/refusal/calibration against original source; generated text is not source-equivalent, external egress refused without authorization.
L67: - [ ] MM-BON-01..08: PTQ1_0/PQ2_0 packed source scales/signs/padding plus mandatory 1024 Hadamard activation transform; wrong codec or plain-Q2 path refused, original scalar/CPU/device source parity separately qualified.
L68: - [ ] MM-13..17/MM-19: real per-session/turn/transport epochs; stale ACK ignored, duplicate reconnect cursor idempotent/authenticated/bounded, playback progress remains uncertain when missing, slow clients do not release device leases or grow queues indefinitely.
L69: - [ ] MM-18/MM-22/MM-23: ten speech/five video mixed jobs, fair shared physical admission and legal solver/frame yield; no per-packet catalog/router/global snapshot or silent precision/step downgrade, coupled output stays unplayable until both tracks valid.
L70: - [ ] MM-SRV-01..12/MM-20/21/24: exact versioned SDK/protocol/field/task conformance, hosted accepted-timeout Unknown/idempotent reconciliation, callback/signature/TTL/MIME bounds, malformed media/unauthorized egress/cross-tenant replay refused before side effects.
L71: - [ ] MM-I0 change-radius drill: small encoder/finite task and iterative mock use existing source/state/resource owners; no central router/worker rewrite or duplicate runtime; original Qwen gates stay unchanged.
L72: - [ ] Eligible source-real CPU→physical full-model→playable-stream→soft-QoS gates: exact licensed checkpoints/processors/codecs and original quality/state oracles, real negative cancellation/admission/replay tests and measured cold/warm tails/memory. Mock/reference/region/hosted results never promote another tier.
L73: - [ ] Resolve realtime section18 policy choices explicitly (media numeric policy, first sources, SLO/clock uncertainty, mid-turn changes, persistence, biometric/asset consent, hosted cost/egress, transport packaging and safe physical recovery). User examples do not establish released model IDs or grant execution/provider/download authority.
~~~~~

#### [.agents/plans/numerics-and-context/TODO.md](../plans/numerics-and-context/TODO.md)

~~~~~text
L1286: - [ ] Naturalfeedback/current-root publication and serving integration through originalSession/ResidentProgram. Forced353 diagnostics remainfrontier0/unpublished; candidate IDs[198,599,8,72,18] were not fed back. Separate source-staged per-call binding/publication unit in progress. No serving/performance/fullmodel-default-route acceptance; newimplementation remainsISOonly.
L1288: - [ ] Native2B original-source all-state/natural-feedback qualification and serving integration. Reference success does not establish Zerogravity inference, a driver hard cap or unknown transient highwater; actual baseline is separate from requested relative memory. Benchmarks/longcontexts/27B runtime remain OPEN.
L1303: - [ ] Real current-source qualification remains mandatory before production routing: .8B natural/current-root parity including cached 47→50, physical fault/cancellation/retirement and real-model shutdown, then .8B 512/1K/2K/4K/8K and 16K/32K. Admit 2B contexts only where the exact two-root plan fits.
L1304: - [ ] Current physical blocker: the approved .8B source is now visible at `/home/pvl/.cache/abird/zerogravity/external-baselines/models/Qwen--Qwen3.5-0.8B/2fc06364715b967f1860aea9cf38778875588b17`; its 1,746,942,600-byte safetensor SHA256 is exactly `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. The transient `.agents/runs` native bundle was intentionally purged and no `cuda-kernels.json`/legacy `short-hf-native.json` bundle remains under the repo or user cache. Reacquire/regenerate the qualified native/reference bundle through the maintained capture path; do not restore deleted run directories or substitute another model source.
L1319: - [ ] These are fit/admission results only. Physical correctness, continuation,
L1338: - [ ] Real physical after-launch cancellation/fault and real-model shutdown
L1354: - [ ] This provides the committed-root comparison surface for the real .8B
L1377: - [ ] Execute both phases serially as soon as the approved .8B safetensor shard
L1404: - [ ] Physical execution is currently blocked by provider identity, not code:
L1531: - [ ] When the approved source tree, pinned native bundle payloads and pinned
~~~~~

#### [.agents/plans/pipeline-composition/FORMATS.md](../plans/pipeline-composition/FORMATS.md)

~~~~~text
L67: - [ ] Pin the exact released variant: original container metadata, byte order,
L71: - [ ] Declare each operator's weight/input/output layout, activation coding,
L75: - [ ] Validate immutable source backing/identity/ranges, actual producer and
L78: - [ ] Qualify CPU, CUDA, HIP and Vulkan independently using actual original
L82: - [ ] Qualify each complete model/checkpoint/profile/context against its pinned
L85: - [ ] ROOT reviews assembled source, affected tests and final `scripts/check.sh`.
~~~~~

#### [.agents/plans/pipeline-composition/TODO.md](../plans/pipeline-composition/TODO.md)

~~~~~text
L1150: - [ ] OSS release/distribution naming and "latest" pointers remain
L1152: - [ ] Remote routed pipelines/peers, encrypted hosted gateways and
L1167: - [ ] Connect authenticated application/conversation history providers to
L1175: - [ ] Source execution: bind actual learned model, tokenizer, processor
L1179: - [ ] Single-process multi-model scheduler: immutable source residency,
L1184: - [ ] Pipeline runtime/hot reload: per-session model identity, graph generation,
L1188: - [ ] API serving: explicit auth/bind/route config and tested OpenAI
L1192: - [ ] Context-aware source-real voice pipeline: stage-specific ASR prompt/
L1202: - [ ] Actual staged ASR + diarization (speaker-tagged timestamps), ASR
L1207: - [ ] Optimize model execution: Qwen3.5 2B, Qwen3.8 27B
L1212: - [ ] Complete remaining exact Q2/Q3.x/Q4 quant source pipelines,
L1217: - [ ] Trained and streaming multi-model parity, real media correctness,
L1224: - [!] HIPv4 first healthy57492 refused before child/model/GPU at old-Q import receipt schema; actual source/binary/owner closure preserved, no inference result. Controlv5 real metadata-only preflight accepted both actual receipt schemas but independent review found missing finalizer import alarm_until; distinct control-only successor required before fresh actual serial cases. No source rebuild/import/copy/download needed.
~~~~~

#### [.agents/plans/platform-and-release/TODO.md](../plans/platform-and-release/TODO.md)

~~~~~text
L330: - [ ] Future all-backend distributed native artifacts: qualify toolchain,
L335: - [ ] Qualify all six [CPU release definitions](../../../docs/DEVELOPMENT.md#cpu-cross-release-definitions) with actual target execution, installer checksum/version/refusal cases and platform signing/authenticity policy. Build definitions and same-host checks do not establish other-target support.
L336: - [ ] Test enabled NixOS service lifecycle and runtime-secret handling after serving is implemented; the currently disabled service definition and module evaluation are not a running-server claim.
~~~~~

#### [.agents/plans/programmable-service/TODO.md](../plans/programmable-service/TODO.md)

~~~~~text
L2685: - [ ] M: embedded/attached/MCP parity for supported native operations, bootstrap
L2687: - [ ] C: real authored-model reference/state acceptance, task edge/backpressure/
L2689: - [ ] K: actual multi-operation replacement numerical/state/escaping-output
L2691: - [ ] E: complete workload denominators/measurement boundaries, budget/observer
L2693: - [ ] S: actual qualified continuation and corrupt/stale/incompatible refusal,
L2695: - [ ] X: actual artifact/worker execution, budgets, isolation, cancellation,
L2697: - [ ] Joint native SDK/MCP author → compose → map → measure → activate → save/
L2699: - [ ] Complete scripts/check.sh on each accepted assembled implementation batch
~~~~~

#### [.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)

~~~~~text
L1098: - [ ] **Source/profile integration:** use the actual source/profile and retain
L1102: - [ ] **Allocator/COW:** test full/partial/tail pages, randomized physical block
L1106: - [ ] **Paged kernels:** compare independent contiguous reference, B1 and native
L1111: - [ ] **Hybrid prefix reuse:** compare cache-disabled replay to miss/partial/full
L1115: - [ ] **Real model composition:** both approved .8B/2B sources, full248320 logits
L1119: - [ ] **Physical failures:** cancel before submit, in flight and after Ready
L1123: - [ ] **Worker/HTTP:** real JSON/SSE, raw token IDs, text/usage/EOS/finish, aliases,
L1126: - [ ] **Assembled acceptance:** relevant source/state/cancel/physical and release
~~~~~

## E. Reading and preservation contract

The main handoff states the current implementation, exact recovery results,
next desktop primitives, Windows ARM64 HIP exclusion, FlashAttention/
FlashInfer decoupling, dynamic musl Vulkan/GNU service attachment and
Gemma 4 last. This companion retains original authoritative links and all
new commit history, plus exact owning open sections from the source
snapshot. Historical text, old qualification counts, and obsolete prompts
cannot enlarge current supported capabilities or override the live queue.
Current source/tests/results, actual model identities, original physical
owners and current user instructions decide acceptance. No per-helper
receipt workflow or new mandatory snapshot process.
