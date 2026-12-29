#!/usr/bin/env python3
"""Paired, source-attested OpenAI serving comparison with vLLM.

Default benchmarks two already-running OpenAI chat endpoints. Optional
strict launch specs serialize owned foreground providers on limited hardware.
It installs no SDK/models, does not infer model source identity from
display names, and does not promote operator-stage timings to
full-model/vLLM parity.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import re
import runpy
import statistics
from pathlib import Path
import urllib.request


BENCH = runpy.run_path(str(Path(__file__).with_name("serve-bench.py")))
bench = BENCH["bench"]
stream_one = BENCH["stream_one"]
strict_json = BENCH["strict_json"]
workload_records = BENCH["workload_records"]
load_workload = BENCH["load_workload"]
request_kind_valid = BENCH["request_kind_valid"]
MAX_PROMPT_BYTES = BENCH["MAX_PROMPT_BYTES"]
MAX_WORKLOAD_PROMPT_BYTES = BENCH["MAX_WORKLOAD_PROMPT_BYTES"]
LIFECYCLE = runpy.run_path(str(Path(__file__).with_name("serve-lifecycle.py")))


def valid_sha(value: str | None) -> bool:
    return value is not None and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def validate_comparison_bounds(requests: int, concurrencies: list[int], max_tokens: int,
                               timeout: float, prompt: str, workload: object) -> None:
    if (type(requests) is not int or not 1 <= requests <= 1024
            or not all(type(n) is int and 1 <= n <= min(requests, 64) for n in concurrencies)):
        raise ValueError("comparison requests 1..1024 and concurrent 1..64")
    if (type(max_tokens) is not int or not 1 <= max_tokens <= BENCH["MAX_OUTPUT_TOKENS"]
            or not isinstance(timeout, (int, float)) or isinstance(timeout, bool)
            or not 1 <= timeout <= BENCH["MAX_REQUEST_SECONDS"]):
        raise ValueError("comparison timeout/token bounds")
    prompt_bytes = len(prompt.encode()) if isinstance(prompt, str) else 0
    if (not prompt_bytes or prompt_bytes > MAX_PROMPT_BYTES
            or workload is None and prompt_bytes * requests > MAX_WORKLOAD_PROMPT_BYTES):
        raise ValueError("comparison prompt/workload out of bounds")


def preflight(url: str, model: str, key: str | None) -> None:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    request = urllib.request.Request(url.rstrip("/") + "/v1/models", headers=headers)
    with urllib.request.urlopen(request, timeout=10) as response:
        data = json.load(response)
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise ValueError(f"{url}: not an OpenAI model listing")
    if model not in {m.get("id") for m in data["data"] if isinstance(m, dict)}:
        raise ValueError(f"{url}: required route {model!r} is not registered")


def warmup(url: str, model: str, prompt: str, max_tokens: int, timeout: float,
           key: str | None, *, request_kind: str, return_token_ids: bool = False,
           owned=None) -> None:
    outcome = stream_one(url, model, prompt, max_tokens, timeout, key,
                         request_id="serve-compare-warmup", return_token_ids=return_token_ids,
                         request_kind=request_kind)
    if owned is not None:
        owned.record_warmup(dict(max_tokens=max_tokens, **asdict(outcome)))
    if not outcome.completed:
        if owned is not None:
            raise ValueError(f"owned provider warmup failed; inspect {owned.receipt_path}")
        raise ValueError(f"warmup failed for {model}: {outcome.error}")


def normalize_output_pair(zg: dict, vllm: dict) -> dict:
    """Estimate equal-total-output cost, anchored to one measured workload.

    Keep the smaller output population entirely measured. For the longer
    population contract only its observed post-first-text service time,
    proportionally to additional reported output tokens. Preserve TTFT,
    backlog and original client overhead. Never invent a changed refill
    schedule: window estimates cover serial closed-loop or a single wave.
    """
    samples = {"zerogravity": zg, "vllm": vllm}

    def unavailable(reason):
        return {"available": False, "reason": reason}

    def rows(sample):
        return {r["request_id"]: r for r in sample["requests"]}

    actual = {name: rows(sample) for name, sample in samples.items()}
    if not actual["zerogravity"] or actual["zerogravity"].keys() != actual["vllm"].keys():
        return unavailable("different_request_population")
    count = len(actual["zerogravity"])
    for sample in samples.values():
        if (sample["completed_requests"] != count or sample["offered_requests"] != count
                or len(sample["requests"]) != count or sample["completions_without_usage"] != 0
                or sample.get("errors")):
            return unavailable("incomplete_requests_or_usage")
    if zg["concurrency"] != vllm["concurrency"]:
        return unavailable("different_concurrency")
    fields = ("prompt_sha256", "max_tokens", "usage_reported_input_tokens")
    for identity in actual["zerogravity"]:
        a, b = (actual[name][identity] for name in samples)
        if any(a.get(key) is None or a.get(key) != b.get(key) for key in fields):
            return unavailable("different_or_missing_input_identity")
    totals = {}
    for name, population in actual.items():
        for r in population.values():
            output = r.get("usage_reported_completion_tokens")
            inputs = r.get("usage_reported_input_tokens")
            ttft, elapsed = r.get("service_ttft_seconds"), r.get("service_elapsed_seconds")
            if (not r.get("completed") or type(output) is not int or not 1 <= output <= r["max_tokens"]
                    or type(inputs) is not int or inputs < 0
                    or r.get("usage_reported_total_tokens") != inputs + output
                    or not BENCH["number"](elapsed, 0, float("inf"))
                    or not BENCH["number"](ttft, 0, elapsed)):
                return unavailable("missing_or_invalid_usage_or_timing")
        totals[name] = sum(r["usage_reported_completion_tokens"] for r in population.values())
        if totals[name] != samples[name]["usage_reported_completion_tokens"]:
            return unavailable("inconsistent_output_total")

    target = min(totals.values())
    metrics = {}
    for name, sample in samples.items():
        total = totals[name]
        window = sample["offered_window_seconds"]
        if (not BENCH["number"](window, .000000001, float("inf"))
                or not BENCH["number"](sample["reported_tokens_per_offered_second"], .000000001, float("inf"))):
            return unavailable("invalid_offered_window_or_rate")
        if total == target:
            metrics[name] = {
                "kind": "measured",
                "actual_output_tokens": total,
                "output_tokens": target,
                "offered_window_seconds": window,
                "output_tokens_per_second": sample["reported_tokens_per_offered_second"],
                "latency_p95_seconds": sample["latency_p95_seconds"],
                "ttft_p95_seconds": sample["ttft_p95_seconds"],
                "post_first_text_scale": 1.,
            }
            continue

        # Each completed response has an observed first text event. Keep
        # that fixed cost; contract only the remaining generation interval.
        scale = (target - count) / (total - count)
        saved, latencies, ends, estimated_ends = [], [], [], []
        for r in actual[name].values():
            elapsed, ttft = r["service_elapsed_seconds"], r["service_ttft_seconds"]
            dispatch, backlog = r.get("dispatched_at_seconds"), r.get("client_backlog_seconds")
            if (not BENCH["number"](dispatch, 0, window)
                    or not BENCH["number"](backlog, 0, window)):
                return unavailable("missing_dispatch_timing")
            duration = ttft + (elapsed - ttft) * scale
            saved.append(elapsed - duration)
            latencies.append(backlog + duration)
            ends.append(dispatch + elapsed)
            estimated_ends.append(dispatch + duration)
        if sample["arrival_mode"] != "closed_loop_bounded_concurrency":
            return unavailable("changed_open_loop_schedule_not_estimated")
        if sample["concurrency"] == 1:
            # Preserve the measured serial inter-request and client overhead.
            estimate = window - sum(saved)
        elif sample["concurrency"] == count:
            # A single offered population: preserve actual dispatch offsets
            # and client overhead after its last observed completion.
            estimate = window - (max(ends) - max(estimated_ends))
        else:
            return unavailable("changed_refill_schedule_not_estimated")
        if not BENCH["number"](estimate, .000000001, window):
            return unavailable("invalid_normalized_window")
        metrics[name] = {
            "kind": "estimated",
            "actual_output_tokens": total,
            "output_tokens": target,
            "offered_window_seconds": estimate,
            "output_tokens_per_second": target / estimate,
            "latency_p95_seconds": BENCH["percentile"](latencies, .95),
            "ttft_p95_seconds": sample["ttft_p95_seconds"],
            "post_first_text_scale": scale,
        }
    a, b = (metrics[label]["output_tokens_per_second"] for label in samples)
    return {
        "available": True,
        "target_output_tokens": target,
        "metrics_by_provider": metrics,
        "zerogravity_over_vllm_output_throughput_ratio": a / b if a is not None and b else None,
        "same_per_request_output_lengths": all(
            actual["zerogravity"][key]["usage_reported_completion_tokens"]
            == actual["vllm"][key]["usage_reported_completion_tokens"] for key in actual["zerogravity"]),
        "semantics": "Equal-total-output estimate; the shorter workload remains measured. "
                     "Only longer post-first-text service intervals are contracted at their observed mean rate. "
                     "Actual TTFT is unchanged. Concurrent contention, EOS and delivery may change; "
                     "this is not a measured rerun, token-level ITL or numerical equivalence.",
    }


def normalized_repetitions(group: list[dict], matched_source: bool, matched_tokenizer: bool) -> dict:
    """Normalize each adjacent pair in ABBA/BAAB, not pooled synthetic arms."""
    if not matched_source or not matched_tokenizer:
        return {"available": False, "reason": "missing_matched_source_or_tokenizer_attestation"}
    pairs = []
    for rep in sorted({sample["repetition"] for sample in group}):
        ordered = sorted((sample for sample in group if sample["repetition"] == rep),
                         key=lambda sample: sample["order_position"])
        for index in (0, 2):
            pair = {sample["provider"]: sample for sample in ordered[index:index + 2]}
            if pair.keys() != {"zerogravity", "vllm"}:
                return {"available": False, "reason": "incomplete_pair"}
            result = normalize_output_pair(pair["zerogravity"], pair["vllm"])
            pairs.append(dict(repetition=rep, pair_index=index // 2, **result))
    if not pairs or not all(pair["available"] for pair in pairs):
        return {"available": False, "reason": "incomplete_or_unsupported_pair", "pairs": pairs}
    return {
        "available": True,
        "pairs": pairs,
        "median_pair_throughput_ratio": statistics.median(
            pair["zerogravity_over_vllm_output_throughput_ratio"] for pair in pairs),
        "semantics": "Median of pair-specific equal-output ratios. Each pair retains at least one actual arm.",
    }


def realistic_summary(group: list[dict], matched_source: bool, matched_tokenizer: bool) -> dict:
    """Compare actual work, without requiring the same generated text."""
    per = {label: [r for r in group if r["provider"] == label]
           for label in ("zerogravity", "vllm")}
    def inputs(sample):
        return {r["request_id"]: (r["prompt_sha256"], r["max_tokens"],
                    r["usage_reported_input_tokens"]) for r in sample["requests"]}
    baseline = inputs(group[0])
    complete = all(s["completed_requests"] == s["offered_requests"]
                   and s["completions_without_usage"] == 0
                   and all(r["usage_reported_input_tokens"] is not None
                           and r["usage_reported_completion_tokens"] is not None
                           and r["usage_reported_completion_tokens"] > 0
                           and r["service_ttft_seconds"] is not None
                           and r["usage_reported_total_tokens"] is not None
                           for r in s["requests"]) for s in group)
    same_inputs = complete and all(inputs(s) == baseline for s in group)
    lengths = {}
    for s in group:
        for r in s["requests"]:
            if r["completed"] and r["usage_reported_completion_tokens"] is not None:
                lengths.setdefault(r["request_id"], []).append(r["usage_reported_completion_tokens"])
    # Flag materially different amounts of generated work, including
    # within-provider variation. Small outputs get a two-token tolerance.
    divergent = sorted(k for k, ns in lengths.items()
                       if max(ns) - min(ns) > max(2, .2 * max(ns)))
    comparable = bool(same_inputs and matched_source and matched_tokenizer and not divergent)
    def median_known(ns):
        return statistics.median(ns) if ns and all(n is not None for n in ns) else None
    def provider(samples):
        rows = [r for s in samples for r in s["requests"] if r["completed"]]
        counts = [r["usage_reported_completion_tokens"] for r in rows
                  if r["usage_reported_completion_tokens"] is not None]
        input_counts = [r["usage_reported_input_tokens"] for r in rows
                        if r["usage_reported_input_tokens"] is not None]
        post_first = [
            max(0., r["service_elapsed_seconds"] - r["service_ttft_seconds"])
            / (r["usage_reported_completion_tokens"] - 1)
            for r in rows if r["service_ttft_seconds"] is not None
            and (r["usage_reported_completion_tokens"] or 0) > 1
        ]
        return {
            "output_tokens_per_second_median": median_known([s["reported_tokens_per_offered_second"] for s in samples]),
            "ttft_p50_seconds_median": median_known([s["ttft_p50_seconds"] for s in samples]),
            "ttft_p95_seconds_median": median_known([s["ttft_p95_seconds"] for s in samples]),
            "latency_p50_seconds_median": median_known([s["latency_p50_seconds"] for s in samples]),
            "latency_p95_seconds_median": median_known([s["latency_p95_seconds"] for s in samples]),
            "post_first_text_seconds_per_additional_reported_token_median": median_known(post_first),
            "input_tokens_min": min(input_counts, default=None),
            "input_tokens_max": max(input_counts, default=None),
            "output_tokens_min": min(counts, default=None),
            "output_tokens_max": max(counts, default=None),
            "output_tokens_mean": statistics.mean(counts) if counts else None,
            "length_limited_requests": sum(s["length_limited_requests"] for s in samples),
            "cached_input_tokens_reported": median_known([s["usage_reported_cached_input_tokens"] for s in samples]),
        }
    results = {label: provider(samples) for label, samples in per.items()}
    a, b = (results[label]["output_tokens_per_second_median"] for label in ("zerogravity", "vllm"))
    return {
        "all_requests_and_usage_complete": complete,
        "matched_actual_input_tokens": same_inputs,
        "output_length_comparable": complete and not divergent,
        "divergent_output_length_request_ids": divergent,
        "comparable_reported_workload": comparable,
        "metrics_by_provider": results,
        "equal_output_normalization": normalized_repetitions(group, matched_source, matched_tokenizer),
        "zerogravity_over_vllm_output_throughput_ratio": round(a / b, 5) if comparable and a is not None and b else None,
        "semantics": "Reported work only; natural EOS, text/IDs may differ. Post-first-text timing includes delivery/terminal overhead, not provider token ITL. Source attestation remains caller-supplied.",
    }


def comparison(
    zg: str, vllm: str, zg_model: str, vllm_model: str, prompt: str,
    requests: int, concurrencies: list[int], max_tokens: int,
    zg_key: str | None, vllm_key: str | None,
    source_hashes: tuple[str | None, str | None],
    tokenizer_hashes: tuple[str | None, str | None],
    repetitions: int, timeout: float, *, workload: list[dict] | None = None,
    ttft_slo_seconds: float | None = None, chunk_slo_seconds: float | None = None,
    itl_slo_seconds: float | None = None,
    snapshot_urls: tuple[str | None, str | None] = (None, None),
    token_trace_paths: tuple[str | None, str | None] = (None, None),
    max_pending: int | None = None, launch_deadline_seconds: float | None = None,
    return_token_ids: bool = False, request_kind: str = "chat",
    provider_lifecycle: dict | None = None,
    lifecycle_output_dir: str | None = None,
    comparison_mode: str = "exact", warmup_prompt: str | None = None,
    warmup_max_tokens: int | None = None, closed_loop_workload: bool = False,
) -> dict:
    request_kind_valid(request_kind, return_token_ids)
    if zg.rstrip("/") == vllm.rstrip("/"):
        raise ValueError("comparator needs two distinct endpoints")
    if (not 1 <= repetitions <= 4 or not 1 <= len(concurrencies) <= 8
            or len(set(concurrencies)) != len(concurrencies)):
        raise ValueError("repetitions 1..4; 1..8 distinct concurrency values")
    validate_comparison_bounds(requests, concurrencies, max_tokens, timeout, prompt, workload)
    if workload is not None:
        checked = workload_records(workload, max_tokens)
        if len(checked) != requests:
            raise ValueError("workload count differs from comparison requests")
        workload = [{k: v for k, v in row.items() if k != "input_index"} for row in checked]
        if closed_loop_workload and any(row["arrival_seconds"] != 0 for row in workload):
            raise ValueError("closed-loop workload cannot contain scheduled nonzero arrivals")

    if return_token_ids and (timeout > BENCH["MAX_WIRE_SECONDS"]
            or any(row["max_tokens"] > BENCH["MAX_WIRE_OUTPUT_TOKENS"]
                   for row in (workload or [{"max_tokens": max_tokens}]))):
        raise ValueError("wire token observations retain their original 512-token/600-second bounds")
    if comparison_mode not in {"exact", "realistic"}:
        raise ValueError("comparison mode must be exact or realistic")
    if warmup_prompt is not None and (not warmup_prompt or len(warmup_prompt.encode()) > MAX_PROMPT_BYTES):
        raise ValueError("bounded nonempty warmup prompt required")
    if comparison_mode == "realistic":
        if workload is None:
            raise ValueError("realistic mode requires a shared prepared workload")
        if warmup_prompt is None or warmup_prompt in {r["prompt"] for r in workload}:
            raise ValueError("realistic mode requires a distinct warmup prompt")
    warm_prompt = warmup_prompt if warmup_prompt is not None else (workload[0]["prompt"] if workload else prompt)
    first_cap = workload[0]["max_tokens"] if workload else max_tokens
    if isinstance(provider_lifecycle, dict) and provider_lifecycle.get("policy") == "cold_process":
        if warmup_max_tokens is not None:
            raise ValueError("cold_process does not run a warmup")
    elif warmup_max_tokens is None:
        warmup_max_tokens = first_cap
    elif type(warmup_max_tokens) is not int or not 1 <= warmup_max_tokens <= first_cap:
        raise ValueError("warmup cap must be between 1 and the first request's token cap")

    endpoints = {
        "zerogravity": (zg, zg_model, zg_key),
        "vllm": (vllm, vllm_model, vllm_key),
    }
    lifecycle = (LIFECYCLE["LifecyclePlan"](provider_lifecycle,
        {label:item[0] for label,item in endpoints.items()}, lifecycle_output_dir)
        if provider_lifecycle is not None else None)
    if lifecycle is not None:
        for index,label in enumerate(["zerogravity", "vllm"]):
            lifecycle.preflight_executable(label)
            declared = lifecycle.spec["providers"][label]["declarations"]
            if ((source_hashes[index] is not None and source_hashes[index] != declared["source_sha256"])
                    or (tokenizer_hashes[index] is not None and tokenizer_hashes[index] != declared["tokenizer_sha256"])):
                raise ValueError("lifecycle declarations disagree with explicit comparison source/tokenizer hashes")
    if lifecycle_output_dir is not None and lifecycle is None:
        raise ValueError("lifecycle output directory requires provider launch specs")
    if lifecycle is None:
        for url, model, key in endpoints.values():
            preflight(url, model, key)
            warmup(url, model, warm_prompt, warmup_max_tokens, timeout, key,
                   request_kind=request_kind, return_token_ids=return_token_ids)

    matched_source = (
        all(valid_sha(x) for x in source_hashes)
        and source_hashes[0] == source_hashes[1]
    )
    matched_tokenizer = (
        all(valid_sha(x) for x in tokenizer_hashes)
        and tokenizer_hashes[0] == tokenizer_hashes[1]
    )
    rows = []
    for concurrency in concurrencies:
        for rep in range(repetitions):
            # Each ABBA has equal order opportunities, no simultaneous
            # GPU interference. Alternate first service by repetition.
            order = ["zerogravity", "vllm", "vllm", "zerogravity"]
            if rep % 2:
                order = ["vllm", "zerogravity", "zerogravity", "vllm"]
            for position, label in enumerate(order):
                url, model, key = endpoints[label]
                provider_index = 0 if label == "zerogravity" else 1
                def measure():
                    measured = bench(
                        url, model, prompt, requests, concurrency,
                        max_tokens, timeout, key, workload=workload,
                        ttft_slo_seconds=ttft_slo_seconds, chunk_slo_seconds=chunk_slo_seconds,
                        itl_slo_seconds=itl_slo_seconds, snapshot_url=snapshot_urls[provider_index],
                        token_trace_path=token_trace_paths[provider_index], max_pending=max_pending,
                        launch_deadline_seconds=launch_deadline_seconds,
                        return_token_ids=return_token_ids, request_kind=request_kind,
                        closed_loop_workload=closed_loop_workload,
                    )
                    measured.update(provider=label,repetition=rep,order_position=position,
                        paired_order="BAAB" if rep % 2 else "ABBA")
                    return measured
                if lifecycle is None:
                    result = measure()
                else:
                    with lifecycle.sample(label, lambda: preflight(url, model, key)) as owned:
                        if lifecycle.spec["policy"] == "warmed_process":
                            warmup(url, model, warm_prompt, warmup_max_tokens, timeout, key,
                                   request_kind=request_kind, return_token_ids=return_token_ids, owned=owned)
                        result = measure()
                        owned.record_measurement(result)
                    result["provider_lifecycle_receipt"] = owned.receipt
                    result["provider_lifecycle_receipt_path"] = str(owned.receipt_path)
                rows.append(result)

    summaries = []
    for concurrency in concurrencies:
        group = [r for r in rows if r["concurrency"] == concurrency]
        per = {
            label: [r for r in group if r["provider"] == label]
            for label in endpoints
        }
        successful = all(
            r["completed_requests"] == requests
            and r["completions_without_usage"] == 0
            and r["reported_tokens_per_offered_second"] is not None
            for samples in per.values() for r in samples
        )
        # Match each workload identity separately: different prompts may have
        # different correct outputs. Usage/finish equality is a separate gate.
        def signature(sample, include_usage=False):
            return {r["request_id"]: (r["prompt_sha256"], r["max_tokens"], r["output_sha256"])
                    + ((r["usage_reported_input_tokens"], r["usage_reported_completion_tokens"],
                        r["usage_reported_total_tokens"], r["finish_reason"]) if include_usage else ())
                    for r in sample["requests"]}
        baseline = signature(per["zerogravity"][0])
        baseline_usage = signature(per["zerogravity"][0], True)
        exact_text = successful and all(signature(r) == baseline for r in group)
        input_usage_complete = successful and all(
            row["usage_reported_input_tokens"] is not None and row["usage_reported_total_tokens"] is not None
            for sample in group for row in sample["requests"])
        exact_usage = input_usage_complete and all(signature(r, True) == baseline_usage for r in group)
        trace_complete = all(r["provider_token_trace"]["status"] == "provider_bound_complete" for r in group)
        def token_signature(sample):
            return {identity: evidence["token_ids"] for identity, evidence in
                    sample["provider_token_trace"]["requests"].items()}
        exact_tokens = (trace_complete and all(token_signature(r) == token_signature(group[0]) for r in group))
        wire_ids_complete = successful and all(
            row.get("wire_token_observation") is not None
            and row["wire_token_observation"]["status"] == "provider_bound_complete_ids"
            for sample in group for row in sample["requests"])
        def wire_signature(sample):
            return {row["request_id"]: row["wire_token_observation"]["token_ids"] for row in sample["requests"]}
        wire_ids_match = wire_ids_complete and all(wire_signature(sample) == wire_signature(group[0]) for sample in group)
        comparable = (successful and exact_text and exact_usage and matched_source and matched_tokenizer
                      and (not return_token_ids or wire_ids_match))
        medians = {
            label: statistics.median(
                r["reported_tokens_per_offered_second"] for r in samples
                if r["reported_tokens_per_offered_second"] is not None
            ) if all(r["reported_tokens_per_offered_second"] is not None for r in samples)
            else None
            for label, samples in per.items()
        }
        rate_zg, rate_vllm = medians["zerogravity"], medians["vllm"]
        summaries.append({
            "concurrency": concurrency,
            "completed_all_requests": successful,
            "exact_output_text_sha256_matched": bool(exact_text),
            "exact_usage_and_finish_matched": bool(exact_usage),
            "input_and_total_usage_complete": bool(input_usage_complete),
            "provider_bound_output_token_ids_matched": bool(exact_tokens) if trace_complete else None,
            "response_bound_output_token_ids_matched": bool(wire_ids_match) if wire_ids_complete else None,
            "response_token_ids_complete": wire_ids_complete,
            "client_token_delivery_itl_p95_seconds_median_by_provider": {
                label: statistics.median(sample["wire_token_metrics"]["client_token_delivery_itl_p95_seconds"] for sample in samples)
                if all(sample["wire_token_metrics"]["completed_requests_with_individual_token_delivery"] == requests
                    and sample["wire_token_metrics"]["client_token_delivery_itl_p95_seconds"] is not None for sample in samples) else None
                for label,samples in per.items()},
            "source_sha256_declared_identical": bool(matched_source),
            "tokenizer_sha256_declared_identical": bool(matched_tokenizer),
            "comparable_with_caller_supplied_source_attestation": bool(comparable),
            "independent_source_numeric_state_equivalence": "NOT_ESTABLISHED",
            "zerogravity_tokens_per_second_median": rate_zg,
            "vllm_tokens_per_second_median": rate_vllm,
            "zerogravity_over_vllm_median_goodput_ratio":
                round(rate_zg / rate_vllm, 5)
                if comparable and rate_zg is not None and rate_vllm else None,
            "legacy_goodput_ratio_semantics": "usage_reported_throughput_not_SLO_goodput",
            "zerogravity_over_vllm_reported_throughput_ratio":
                round(rate_zg / rate_vllm, 5)
                if comparable and rate_zg is not None and rate_vllm else None,
            "qualified_source_correct_slo_goodput_ratio": None,
            "vllm_equivalent": "NOT_ESTABLISHED",
        })
        if comparison_mode == "realistic":
            summaries[-1]["realistic"] = realistic_summary(group, matched_source, matched_tokenizer)
    report = {
        "schema": "zerogravity.serving.vllm-comparison.v2",
        "request_kind": request_kind,
        "comparison_mode": comparison_mode,
        "warmup_prompt_sha256": hashlib.sha256(warm_prompt.encode()).hexdigest(),
        "warmup_max_tokens": warmup_max_tokens,
        "benchmark_input_sha256": hashlib.sha256(
            json.dumps(workload, sort_keys=True, separators=(",", ":")).encode()
            if workload is not None else prompt.encode()).hexdigest(),
        "model_routes": {"zerogravity": zg_model, "vllm": vllm_model},
        "attestation": {
            "source_hashes": list(source_hashes),
            "tokenizer_hashes": list(tokenizer_hashes),
            "trust": "caller_provided_not_independently_cryptographically_verified",
        },
        "run_order": "alternating_ABBA_BAAB",
        "order_balance_complete": repetitions % 2 == 0,
        "provider_order_by_repetition": [
            ["vllm", "zerogravity", "zerogravity", "vllm"] if rep % 2 else
            ["zerogravity", "vllm", "vllm", "zerogravity"] for rep in range(repetitions)],
        "warmups_per_endpoint": 1 if lifecycle is None else (2 * repetitions * len(concurrencies) if lifecycle.spec["policy"] == "warmed_process" else 0),
        "runs": rows,
        "summaries": summaries,
        "limitations": [
            "Model name equality does not establish identical learned weights.",
            "Caller source/tokenizer hashes must be independently verified.",
            "SSE chunks do not establish token-level ITL.",
            "Provider token traces validate binding/count/order, not independent physical commits or numerical correctness.",
            "Throughput ratios, including the legacy goodput field, are not qualified SLO-goodput ratios.",
            "Equivalent quantization, physical GPU, driver and policies need external qualification.",
            "No vLLM-equivalent claim follows from faster median rates alone.",
            "Confidence intervals are not estimated; retain raw paired runs for independent statistical analysis.",
        ],
    }
    if lifecycle is not None:
        report["provider_lifecycle"] = lifecycle.manifest
    return report


def self_test() -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    actual_calls = []
    actual_caps = []
    call_lock = threading.Lock()

    class Fake(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/v1/models":
                self.send_error(404)
                return
            raw = json.dumps({"object": "list", "data": [{"id": "fixture"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with call_lock:
                actual_calls.append(self.server.provider_label)
                actual_caps.append(body["max_tokens"])
            assert body["model"] == "fixture"
            if self.path == "/v1/completions":
                prompt = body["prompt"]
            else:
                assert self.path == "/v1/chat/completions"
                prompt = body["messages"][0]["content"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            docs = [
                {"choices": [{"index": 0, "delta": {"content": ("different" if self.server.provider_label == "vllm" else "answer") if prompt == "realistic" else "yes" if prompt == "Hi." else prompt}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
                {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}},
            ]
            if prompt == "no-input-usage":
                docs[-1]["usage"] = {"completion_tokens": 1}
            if self.path == "/v1/completions":
                for doc in docs:
                    for choice in doc["choices"]:
                        choice["text"] = choice.pop("delta").get("content", "")
            if body.get("return_token_ids"):
                provider_id = "chatcmpl-" + self.headers["X-Request-ID"]
                for doc in docs:
                    doc["id"] = provider_id
                docs[0]["choices"][0]["token_ids"] = [10]
                docs[-1]["metrics"] = {"mean_itl_ms":None}
            for doc in docs:
                self.wfile.write(b"data: " + json.dumps(doc).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *_args):
            pass

    servers = [ThreadingHTTPServer(("127.0.0.1", 0), Fake) for _ in range(2)]
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in servers]
    for index, server in enumerate(servers):
        server.provider_label = "zerogravity" if index == 0 else "vllm"
    for thread in threads:
        thread.start()
    try:
        a,b = [f"http://127.0.0.1:{s.server_port}" for s in servers]
        result = comparison(
            a,b,"fixture","fixture","Hi.",2,[1,2],1,None,None,
            ("a"*64,"a"*64),("b"*64,"b"*64),2,10
        )
        assert len(result["runs"]) == 16
        expected_order = ["zerogravity", "vllm", "vllm", "zerogravity",
                          "vllm", "zerogravity", "zerogravity", "vllm"] * 2
        assert [row["provider"] for row in result["runs"]] == expected_order
        # Verify real HTTP endpoint order, excluding one warmup per provider.
        assert actual_calls[:2] == ["zerogravity", "vllm"]
        assert actual_calls[2:] == [provider for provider in expected_order for _ in range(2)]
        assert all(row["completed_all_requests"] for row in result["summaries"])
        assert all(row["exact_output_text_sha256_matched"] for row in result["summaries"])
        assert all(row["comparable_with_caller_supplied_source_attestation"]
                   for row in result["summaries"])
        assert all(row["vllm_equivalent"]=="NOT_ESTABLISHED" for row in result["summaries"])
        assert all(row["qualified_source_correct_slo_goodput_ratio"] is None for row in result["summaries"])
        varied = comparison(a,b,"fixture","fixture","unused",2,[2],1,None,None,
            ("a"*64,"a"*64),("b"*64,"b"*64),1,10,
            workload=[dict(request_id="left", prompt="Left", arrival_seconds=0),
                      dict(request_id="right", prompt="Right", arrival_seconds=0)])
        assert varied["summaries"][0]["exact_output_text_sha256_matched"]
        assert len(set(varied["runs"][0]["output_sha256_by_request"])) == 2
        assert varied["warmup_max_tokens"] == 1
        actual_caps.clear()
        real = comparison(a,b,"fixture","fixture","unused",2,[1],8,None,None,
            ("a"*64,"a"*64),("b"*64,"b"*64),1,10,
            workload=[dict(request_id="real", prompt="realistic", arrival_seconds=0),
                      dict(request_id="real2", prompt="another prompt", arrival_seconds=0)],
            comparison_mode="realistic", warmup_prompt="separate warmup", warmup_max_tokens=2,
            closed_loop_workload=True)
        for cap in (0, 5):
            try:
                comparison(a,b,"fixture","fixture","unused",1,[1],8,None,None,
                    (None,None),(None,None),1,10, warmup_max_tokens=cap,
                    workload=[dict(request_id="real", prompt="realistic", arrival_seconds=0, max_tokens=4)])
                raise AssertionError("warmup exceeded the first request's bounds")
            except ValueError as err:
                assert "warmup cap" in str(err)
        assert real["warmup_max_tokens"] == 2 and actual_caps == [2, 2] + [8] * 8
        assert all(sample["arrival_mode"] == "closed_loop_bounded_concurrency" for sample in real["runs"])
        assert all(row["client_backlog_seconds"] == 0 for sample in real["runs"] for row in sample["requests"])
        summary = real["summaries"][0]
        assert not summary["exact_output_text_sha256_matched"]
        assert summary["zerogravity_over_vllm_reported_throughput_ratio"] is None
        assert summary["realistic"]["comparable_reported_workload"]
        assert summary["realistic"]["zerogravity_over_vllm_output_throughput_ratio"] is not None
        # The report keeps actual lengths and does not call different text exact.
        assert summary["realistic"]["metrics_by_provider"]["zerogravity"]["output_tokens_mean"] == 1
        # Different lengths must remain observable without earning a ratio.
        import copy
        longer = copy.deepcopy(real["runs"])
        longer[1]["requests"][0]["usage_reported_completion_tokens"] = 5
        divergent = realistic_summary(longer, True, True)
        assert divergent["divergent_output_length_request_ids"] == ["real"]
        assert divergent["zerogravity_over_vllm_output_throughput_ratio"] is None
        assert not divergent["equal_output_normalization"]["available"]
        equal = summary["realistic"]["equal_output_normalization"]
        assert equal["available"] and len(equal["pairs"]) == 2
        assert all(m["kind"] == "measured" for pair in equal["pairs"]
                   for m in pair["metrics_by_provider"].values())
        # One side is measured; only post-first-text time of the longer
        # side is contracted, including a one-token difference.
        shorter, longer_sample = copy.deepcopy(real["runs"][:2])
        for sample, outputs in ((shorter, (2, 2)), (longer_sample, (3, 2))):
            sample.update(offered_window_seconds=10., usage_reported_completion_tokens=sum(outputs),
                          reported_tokens_per_offered_second=sum(outputs)/10.,
                          latency_p95_seconds=5., ttft_p95_seconds=1.)
            for index, (row, output) in enumerate(zip(sample["requests"], outputs)):
                row.update(usage_reported_completion_tokens=output,
                           usage_reported_total_tokens=row["usage_reported_input_tokens"]+output,
                           service_ttft_seconds=1., service_elapsed_seconds=4.,
                           dispatched_at_seconds=5.*index, client_backlog_seconds=0.)
        adjusted = normalize_output_pair(shorter, longer_sample)
        assert adjusted["available"] and adjusted["target_output_tokens"] == 4
        m = adjusted["metrics_by_provider"]
        assert m["zerogravity"]["kind"] == "measured" and m["zerogravity"]["offered_window_seconds"] == 10.
        assert m["vllm"]["kind"] == "estimated" and m["vllm"]["offered_window_seconds"] == 8.
        assert m["vllm"]["ttft_p95_seconds"] == 1.
        reversed_pair = normalize_output_pair(longer_sample, shorter)
        assert reversed_pair["available"]
        assert reversed_pair["metrics_by_provider"]["zerogravity"]["kind"] == "estimated"
        assert reversed_pair["metrics_by_provider"]["vllm"]["offered_window_seconds"] == 10.
        # With a single concurrent wave the critical finish, not the sum
        # of the eight request savings, determines the normalized window.
        for sample in (shorter, longer_sample):
            sample["concurrency"] = 2
            sample["offered_window_seconds"] = 5.
            sample["reported_tokens_per_offered_second"] = sample["usage_reported_completion_tokens"]/5.
            for row in sample["requests"]:
                row["dispatched_at_seconds"] = 0.
        concurrent = normalize_output_pair(shorter, longer_sample)
        assert concurrent["metrics_by_provider"]["vllm"]["offered_window_seconds"] == 4.
        assert concurrent["metrics_by_provider"]["zerogravity"]["offered_window_seconds"] == 5.
        observed = comparison(a,b,"fixture","fixture","Hi.",1,[1],1,None,None,
            ("a"*64,"a"*64),("b"*64,"b"*64),1,10,return_token_ids=True)
        assert observed["summaries"][0]["response_bound_output_token_ids_matched"] is True
        assert observed["summaries"][0]["independent_source_numeric_state_equivalence"] == "NOT_ESTABLISHED"
        assert all(sample["wire_token_metrics"]["completed_requests_with_provider_commit_observations"] == 0 for sample in observed["runs"])
        raw = comparison(a,b,"fixture","fixture","Hi.",1,[1],1,None,None,
            ("a"*64,"a"*64),("b"*64,"b"*64),1,10,request_kind="completions")
        assert raw["request_kind"] == "completions"
        assert all(row["request_kind"] == "completions" for row in raw["runs"])
        assert raw["summaries"][0]["exact_usage_and_finish_matched"]
        missing = comparison(a,b,"fixture","fixture","no-input-usage",1,[1],1,None,None,
            ("a"*64,"a"*64),("b"*64,"b"*64),1,10)
        row = missing["summaries"][0]
        assert row["completed_all_requests"] and row["exact_output_text_sha256_matched"]
        assert not row["input_and_total_usage_complete"] and not row["exact_usage_and_finish_matched"]
        assert not row["comparable_with_caller_supplied_source_attestation"]
        assert row["zerogravity_over_vllm_reported_throughput_ratio"] is None
        validate_comparison_bounds(1024,[1,4,8,16,32,64],1,10,"x",object())
        for population,concurrency in [(1025,1),(64,65),(63,64)]:
            try:
                validate_comparison_bounds(population,[concurrency],1,10,"x",object())
                raise AssertionError("comparison population/concurrency cap was not enforced")
            except ValueError:
                pass
        try:
            validate_comparison_bounds(BENCH["MAX_WORKLOAD_PROMPT_BYTES"] // BENCH["MAX_PROMPT_BYTES"] + 1,[1],1,10,"x" * BENCH["MAX_PROMPT_BYTES"],None)
            raise AssertionError("closed-loop 32 MiB total prompt cap was not enforced")
        except ValueError:
            pass
        different = comparison(
            a,b,"fixture","fixture","Hi.",1,[1],1,None,None,
            (None,None),(None,None),1,10
        )
        assert not different["summaries"][0]["comparable_with_caller_supplied_source_attestation"]
        try:
            comparison(a,a,"fixture","fixture","Hi.",1,[1],1,
                       None,None,(None,None),(None,None),1,10)
            raise AssertionError("same endpoint was accepted")
        except ValueError:
            pass
        print("SERVING_VLLM_COMPARATOR_SOURCE_FREE_SELF_TEST_PASS")
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(timeout=3)
    LIFECYCLE["self_test"](comparison)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zg-endpoint",default="http://127.0.0.1:8000")
    parser.add_argument("--vllm-endpoint",default="http://127.0.0.1:8001")
    parser.add_argument("--zg-model")
    parser.add_argument("--vllm-model")
    parser.add_argument("--prompt",default="Hi.")
    parser.add_argument("--requests",type=int,default=4)
    parser.add_argument("--concurrency",default="1,2")
    parser.add_argument("--max-tokens",type=int,default=8)
    parser.add_argument("--repetitions",type=int,default=1)
    parser.add_argument("--timeout",type=float,default=180.)
    parser.add_argument("--workload", help="shared strict JSON open-loop request workload")
    parser.add_argument("--comparison-mode", choices=("exact", "realistic"), default="exact")
    parser.add_argument("--closed-loop-workload", action="store_true",
                        help="dispatch varied zero-arrival workload prompts in bounded closed loop")
    parser.add_argument("--warmup-prompt-file", help="distinct pre-rendered warmup text (required in realistic mode)")
    parser.add_argument("--warmup-max-tokens", type=int,
                        help="unmeasured output cap for both providers (default and ceiling: first request cap)")
    parser.add_argument("--ttft-slo", type=float)
    parser.add_argument("--chunk-slo", type=float, help="SSE chunk proxy, not token ITL")
    parser.add_argument("--itl-slo", type=float, help="requires complete bound provider token events")
    parser.add_argument("--zg-provider-snapshot-url")
    parser.add_argument("--vllm-provider-snapshot-url")
    parser.add_argument("--zg-token-events")
    parser.add_argument("--vllm-token-events")
    parser.add_argument("--request-kind", choices=BENCH["REQUEST_KINDS"], default="chat",
                        help="same text request route for both providers and warmups")
    parser.add_argument("--return-token-ids", action="store_true", help="request and validate actual token IDs from both endpoints; coalesced ID groups do not establish individual delivery ITL")
    parser.add_argument("--max-pending", type=int)
    parser.add_argument("--launch-deadline", type=float)
    parser.add_argument("--zg-source-sha256")
    parser.add_argument("--vllm-source-sha256")
    parser.add_argument("--zg-tokenizer-sha256")
    parser.add_argument("--vllm-tokenizer-sha256")
    parser.add_argument("--zg-key-env",default="ZEROGRAVITY_API_KEY")
    parser.add_argument("--vllm-key-env",default="VLLM_API_KEY")
    parser.add_argument("--provider-lifecycle", help="strict JSON owned foreground launch specs; one fresh process per ABBA/BAAB sample")
    parser.add_argument("--lifecycle-output-dir", help="private per-run receipts/logs (default XDG_STATE_HOME/abird/zerogravity/serve-compare)")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.zg_model or not args.vllm_model:
        parser.error("--zg-model and --vllm-model are required")
    import os
    try:
        concurrencies=list(dict.fromkeys(
            int(item.strip()) for item in args.concurrency.split(",")
        ))
        work = load_workload(args.workload, args.max_tokens) if args.workload else None
        if work is not None:
            work = [{k: v for k, v in row.items() if k != "input_index"} for row in work]
        result=comparison(
            args.zg_endpoint,args.vllm_endpoint,args.zg_model,args.vllm_model,
            args.prompt,len(work) if work is not None else args.requests,concurrencies,args.max_tokens,
            os.environ.get(args.zg_key_env),os.environ.get(args.vllm_key_env),
            (args.zg_source_sha256,args.vllm_source_sha256),
            (args.zg_tokenizer_sha256,args.vllm_tokenizer_sha256),
            args.repetitions,args.timeout, workload=work,
            ttft_slo_seconds=args.ttft_slo, chunk_slo_seconds=args.chunk_slo,
            itl_slo_seconds=args.itl_slo,
            snapshot_urls=(args.zg_provider_snapshot_url, args.vllm_provider_snapshot_url),
            token_trace_paths=(args.zg_token_events, args.vllm_token_events),
            max_pending=args.max_pending, launch_deadline_seconds=args.launch_deadline,
            return_token_ids=args.return_token_ids, request_kind=args.request_kind,
            provider_lifecycle=strict_json(args.provider_lifecycle) if args.provider_lifecycle else None,
            lifecycle_output_dir=args.lifecycle_output_dir,
            comparison_mode=args.comparison_mode,
            warmup_prompt=Path(args.warmup_prompt_file).read_text() if args.warmup_prompt_file else None,
            warmup_max_tokens=args.warmup_max_tokens,
            closed_loop_workload=args.closed_loop_workload,
        )
    except (OSError,ValueError,KeyError) as err:
        parser.exit(2,f"Cannot compare endpoints: {err}\n")
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
