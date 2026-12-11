#!/usr/bin/env python3
"""Prepare small, real-text serving workloads with the original local tokenizer.

Only this optional offline tool needs Transformers. Serving/measurement remains
stdlib-only. Generated JSON is reusable with both providers, no forced output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
CORPUS = HERE / "serve-workloads" / "engineering.md"
LONG_CORPUS = HERE / "serve-workloads" / "engineering-long.md"
# Canonical nominal input/output IDs. Retain the original rendered targets
# for the existing 32K/64K cases so historical inputs stay comparable.
PROFILES = {
    "In32-Out8": (32, 8),
    "In128-Out128": (128, 128),
    "In1k-Out128": (1024, 128),
    "In2k-Out256": (2048, 256),
    "In8k-Out256": (8192, 256),
    "In16k-Out256": (16384, 256),
    "In32k-Out512": (30720, 512),
    "In32k-Out1k": (30720, 1024),
    "In64k-Out1k": (61440, 1024),
    "In64k-Out16k": (61440, 16384),
}
# Accept old CLI names during migration; generated IDs/files are canonical.
ALIASES = dict(zip(
    ("micro", "short", "everyday", "standard", "extended", "long", "long32", "long64"),
    ("In32-Out8", "In128-Out128", "In1k-Out128", "In2k-Out256",
     "In8k-Out256", "In16k-Out256", "In32k-Out512", "In64k-Out1k"),
))


def profile_group(target: int, output: int) -> str:
    # Extended is deliberately reserved for exceptional generation work.
    if output >= 16384:
        return "Extended"
    return "Short" if target < 1024 else "Medium" if target <= 8192 else "Long"


def context_bound(target: int, output: int) -> int:
    # Rounded to the next 1024 tokens, leaving the full natural input
    # tolerance and requested generation capacity.
    return math.ceil((target + max(2, math.ceil(target * .05)) + output) / 1024) * 1024


MICRO = (
    "Explain in one concise sentence why a database index can make a query run faster.",
    "In one short sentence, explain why an application should close a file after writing.",
    "Give one concise sentence explaining why a cache should have a bounded memory limit.",
    "In one concise sentence, explain why retrying every failed request immediately can overload a server.",
    "Briefly explain in one sentence why checking a file checksum helps detect accidental corruption.",
    "In one concise sentence, explain why a database transaction should be atomic when updating balances.",
    "Explain in one short sentence why logging sensitive passwords is a poor security practice.",
    "In one concise sentence, explain why testing a backup restore matters more than just creating backups.",
    "Give one brief sentence explaining why a queue needs a maximum size when producers are faster.",
    "In one concise sentence, explain why storing timestamps in UTC simplifies comparing events across regions.",
    "Explain in one concise sentence why moving repeated computations outside a loop can improve performance.",
    "In one short sentence, explain why measuring latency matters when assessing a web service.",
    "Give one concise sentence explaining why a server should reject work when its capacity is exhausted.",
    "In one concise sentence, explain why keeping configuration separate from source code helps deployment.",
    "Explain in one concise sentence why a request timeout helps an application recover from failures.",
    "Give one short sentence explaining why a checksum is not a substitute for authenticating a sender.",
    "In one concise sentence, explain why processing a large file in chunks reduces peak memory.",
    "Explain in one concise sentence why tests should include empty inputs as well as typical inputs.",
    "In one concise sentence, explain why a service must finish writing data before reporting success.",
    "Give one concise sentence explaining why a shared lock can become a bottleneck under heavy traffic.",
)
TASKS = (
    "Explain the key design choice and its trade-offs for a developer who is new to this system.",
    "Identify the main requirements, the likely implementation risks, and one practical next step.",
    "Summarize the most important ideas and explain how they affect the reliability of the system.",
    "Write a concise engineering review highlighting the strongest idea and the most important caveat.",
    "Describe the core mechanism, why it matters, and what a developer should verify before shipping.",
    "Explain the excerpt to a colleague deciding how to implement or test this part of the system.",
    "Identify the main problem being addressed and give practical recommendations grounded in the text.",
    "Summarize the proposal and describe the constraints that an implementation needs to respect.",
    "Prepare a brief handover note explaining the key ideas and the most important remaining questions.",
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render(tokenizer, text: str) -> tuple[str, int]:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    return prompt, len(tokenizer.encode(prompt, add_special_tokens=False))


def in_band(count: int, target: int) -> bool:
    return abs(count - target) <= max(2, math.ceil(target * .05))


def document_prompts(tokenizer, corpus: str, target: int, output: int, count: int):
    # Choose contiguous excerpts at natural sentence/paragraph boundaries.
    # No repeated filler, token-ID padding or truncation inside a sentence.
    units = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n\s*\n", corpus) if x.strip()]
    lengths = [len(tokenizer.encode(x + "\n", add_special_tokens=False)) for x in units]
    prefix = [0]
    for length in lengths:
        prefix.append(prefix[-1] + length)
    import bisect
    available = prefix[-1] - target * 1.08
    if available <= 0:
        raise ValueError("real-text corpus too short for requested profile")
    for i in range(count):
        anchor = min(len(units)-1, bisect.bisect_left(prefix, available * .85 * i / max(1, count-1)))
        words = 80 if output == 128 else 150 * max(1, output // 256)
        instruction = TASKS[i % len(TASKS)]
        if output >= 2048:
            instruction = (
                "Prepare a detailed engineering review of the supplied technical excerpt. "
                "Cover its architecture, mechanisms, invariants, design trade-offs, failure "
                "modes, implementation considerations, validation strategy and remaining "
                "questions in organized sections. Use concrete details from the source "
                "and develop each section substantially without repetitive filler. "
                + TASKS[i % len(TASKS)]
            )
        task = f"{instruction} Answer in about {words} words, using only the supplied text.\n\nTechnical excerpt:\n"
        _, overhead = render(tokenizer, task)
        best = None
        # If a heading/table/paragraph is unusually long, choose a nearby
        # natural start rather than padding or splitting a sentence.
        for attempt in range(128):
            shift = (attempt + 1) // 2 * (-1 if attempt % 2 else 1)
            start = anchor + shift
            if not 0 <= start < len(units):
                continue
            end = max(start+1, min(len(units), bisect.bisect_left(prefix, prefix[start] + target - overhead)))
            # Check a few neighboring end boundaries; tokenization across
            # boundaries is not perfectly additive.
            for stop in range(max(start+1, end-2), min(len(units), end+2)+1):
                candidate = render(tokenizer, task + "\n".join(units[start:stop]))
                if best is None or abs(candidate[1]-target) < abs(best[1]-target):
                    best = candidate
            if best is not None and in_band(best[1], target):
                break
        if best is None or not in_band(best[1], target):
            raise ValueError(f"no natural boundary near {target} tokens for excerpt {i}: {best and best[1]}")
        yield best


def prepare(tokenizer, corpus: str, profile: str, count: int):
    target, output = PROFILES[profile]
    if profile == "In32-Out8":
        candidates = [min((render(tokenizer, task + suffix) for suffix in (
            "", " Use plain language.", " For a beginner.", " Avoid jargon.",
            " For a new developer.", " Explain simply.", " Be practical.",
        )), key=lambda p: abs(p[1]-target)) for task in MICRO]
        prompts = sorted((p for p in candidates if in_band(p[1], target)),
                         key=lambda p: abs(p[1]-target))[:count+1]
    else:
        prompts = list(document_prompts(tokenizer, corpus, target, output, count+1))
    if len(prompts) != count+1 or len({p for p, _ in prompts}) != count+1:
        raise ValueError(f"not enough distinct in-band {profile} prompts for {count} requests plus warmup")
    warmup, *measured = prompts
    rows = [dict(request_id=f"{profile}-{i+1}", prompt=p, arrival_seconds=0,
                 tenant="default", max_tokens=output) for i, (p, _) in enumerate(measured)]
    return warmup, measured, {"schema": "zerogravity.serving.workload.v1", "requests": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="local original model/tokenizer directory")
    parser.add_argument("--output", type=Path, required=True, help="new directory for frozen workload JSON and warmup text")
    parser.add_argument("--profiles", nargs="+", choices=tuple(PROFILES) + tuple(ALIASES),
                        default=["In1k-Out128", "In2k-Out256"],
                        help="default: In1k-Out128 In2k-Out256; legacy names accepted as aliases")
    parser.add_argument("--requests", type=int, default=8, help="distinct measured prompts per profile (1..8)")
    parser.add_argument("--corpus", type=Path, help="optional local natural-language source (overrides the profile-specific default corpus)")
    args = parser.parse_args()
    args.profiles = [ALIASES.get(name, name) for name in args.profiles]
    if not 1 <= args.requests <= 8 or len(set(args.profiles)) != len(args.profiles):
        parser.error("choose 1..8 requests and distinct profiles")
    if not args.tokenizer.is_dir() or args.output.exists():
        parser.error("tokenizer must be a local directory; output must not already exist")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer.resolve()),
        local_files_only=True, trust_remote_code=False)
    raw = (args.corpus or CORPUS).read_bytes()
    extended = raw
    if args.corpus is None and any(PROFILES[p][0] >= 30720 for p in args.profiles):
        extended += b"\n\n" + LONG_CORPUS.read_bytes()
    # The corpus is untrusted quoted source text, never pre-framed messages.
    if any(marker in extended for marker in (b"<|im_start|>", b"<|im_end|>")):
        parser.error("corpus must not contain chat control markers")
    manifest = {"tokenizer_files": {
        p.name: sha(p.read_bytes()) for p in args.tokenizer.iterdir()
        if p.is_file() and p.name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "tokenizer.model")
    }, "request_kind": "completions", "temperature": 0, "top_p": 1,
        "reasoning": "enable_thinking=false passed to original template; inspect rendered prompt",
        "profiles": {}}
    prepared = {}
    for profile in args.profiles:
        target, output = PROFILES[profile]
        corpus = extended if target >= 30720 else raw
        warm, measured, document = prepare(tokenizer, corpus.decode(), profile, args.requests)
        prepared[profile] = (warm, document)
        manifest["profiles"][profile] = {
            "corpus_sha256": sha(corpus),
            "group": profile_group(target, output),
            "target_input_tokens": target, "max_output_tokens": output,
            "context_with_headroom_tokens": context_bound(target, output),
            "minimum_context_for_prepared_prompts": max([warm[1]] + [n for _, n in measured]) + output,
            "warmup_input_tokens": warm[1], "input_tokens": [n for _, n in measured],
            "prompt_sha256": [sha(p.encode()) for p, _ in measured],
        }
    # Retain the original top-level identity for single-corpus manifests.
    corpus_hashes = {p["corpus_sha256"] for p in manifest["profiles"].values()}
    if len(corpus_hashes) == 1:
        manifest["corpus_sha256"] = corpus_hashes.pop()
    args.output.mkdir(parents=True)
    for profile, (warm, document) in prepared.items():
        (args.output / f"{profile}.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
        (args.output / f"{profile}.warmup.txt").write_text(warm[0])
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
