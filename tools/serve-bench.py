#!/usr/bin/env python3
"""Bounded OpenAI SSE measurements; no inferred source or vLLM equivalence.

Default requests are closed-loop. --workload supplies open-loop arrivals.
SSE intervals measure chunks. Only separately bound provider token events
can supply token ITL; parsing them cannot independently prove commits/math.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import ipaddress
import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path


MIB = 1024 * 1024
MAX_PROMPT_BYTES = 512 * 1024
MAX_WORKLOAD_PROMPT_BYTES = 32 * MIB
MAX_WORKLOAD_FILE_BYTES = 256 * MIB
WORKLOAD_SCHEMA = "zerogravity.serving.workload.v1"
REQUEST_KINDS = ("chat", "completions", "responses")
MAX_SSE_BYTES = 16 * MIB
# Client measurement bounds, not model/provider admission or token-trace
# capacities. Long-output text-only tests may exceed the native 512 cap.
MAX_OUTPUT_TOKENS = 16 * 1024
MAX_REQUEST_SECONDS = 3600
MAX_WIRE_OUTPUT_TOKENS = 512
MAX_WIRE_SECONDS = 600


@dataclass
class Outcome:
    completed: bool
    finish_reason: str | None
    elapsed: float
    ttft: float | None
    itls: list[float]  # Compatibility field: SSE chunk intervals only.
    tokens: int | None
    error: str | None
    output_sha256: str | None = None
    classification: str = "completed"
    http_status: int | None = None
    http_accepted: bool = False
    provider_response_id: str | None = None
    chunk_times: list[float] = field(default_factory=list)
    provider_error_code: str | None = None
    token_observation: dict | None = None
    input_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None


def percentile(values: list[float], percentage: float) -> float | None:
    if not values:
        return None
    series = sorted(values)
    return series[min(len(series) - 1, max(0, math.ceil(len(series) * percentage) - 1))]


def strict_json(path: str, max_bytes: int = 8 * MIB) -> object:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"nonfinite JSON number: {value}")

    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("positive JSON byte limit required")
    with Path(path).open("rb") as source:
        raw = source.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"JSON input exceeds {max_bytes} bytes")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def number(value: object, lower: float, upper: float) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and lower <= value <= upper)


def label(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", value) is not None


def workload_records(value: object, max_tokens: int) -> list[dict]:
    if isinstance(value, dict):
        if set(value) == {"requests"}:
            value = value["requests"]
        elif set(value) == {"schema", "requests"} and value.get("schema") == WORKLOAD_SCHEMA:
            value = value["requests"]
        else:
            raise ValueError("workload object requires requests or the strict workload.v1 envelope")
    if not isinstance(value, list) or not 1 <= len(value) <= 1024:
        raise ValueError("workload requires 1..1024 requests")
    result, seen, total = [], set(), 0
    for index, item in enumerate(value):
        if not isinstance(item, dict) or set(item) - {
            "request_id", "prompt", "arrival_seconds", "tenant", "max_tokens"
        }:
            raise ValueError("unknown workload request field")
        identity = item.get("request_id", f"request-{index}")
        prompt, arrival = item.get("prompt"), item.get("arrival_seconds")
        tenant, limit = item.get("tenant", "default"), item.get("max_tokens", max_tokens)
        if (not label(identity) or identity in seen or not label(tenant)
                or not isinstance(prompt, str) or not prompt or len(prompt.encode()) > MAX_PROMPT_BYTES
                or not number(arrival, 0, 600) or not isinstance(limit, int)
                or isinstance(limit, bool) or not 1 <= limit <= MAX_OUTPUT_TOKENS):
            raise ValueError("invalid/duplicate bounded workload request")
        total += len(prompt.encode())
        if total > MAX_WORKLOAD_PROMPT_BYTES:
            raise ValueError("workload prompts exceed 32 MiB")
        seen.add(identity)
        result.append(dict(request_id=identity, prompt=prompt, arrival_seconds=float(arrival),
                           tenant=tenant, max_tokens=limit, input_index=index))
    return result


def load_workload(path: str, max_tokens: int) -> list[dict]:
    """Read a bounded workload; decoded prompt bytes have a tighter 32 MiB cap."""
    return workload_records(strict_json(path, MAX_WORKLOAD_FILE_BYTES), max_tokens)


def wire_token_observation(groups: list[dict], extension: object, aggregate: object,
                           wire_id: str | None, provider_id: str | None,
                           count: int | None, maximum: int) -> dict:
    """Validate token IDs and distinct clock domains; never derive IDs from text."""
    if (type(maximum) is not int or not 1 <= maximum <= 512
            or (count is not None and (type(count) is not int or not 0 <= count <= maximum))):
        raise ValueError("invalid token-ID usage/capacity")
    identities, arrivals = [], []
    for group in groups:
        ids, at = group.get("token_ids"), group.get("client_received_at_seconds")
        if (not isinstance(ids, list) or not ids or len(ids) > maximum
                or not number(at, 0, 600) or (arrivals and at < arrivals[-1])
                or any(type(token) is not int or not 0 <= token <= 0xFFFFFFFF for token in ids)):
            raise ValueError("invalid bounded token-ID delivery group")
        identities.extend(ids)
        arrivals.append(at)
    if len(identities) > maximum or len(identities) > 512:
        raise ValueError("token-ID observations exceed requested capacity")
    if count is not None and groups and len(identities) != count:
        raise ValueError("actual token-ID count differs from terminal usage")
    # Pinned vLLM _base_request_id honors X-Request-ID, then uses this prefix.
    valid_bindings = all(isinstance(identity, str)
        and re.fullmatch(r"[A-Za-z0-9_.:-]{1,256}", identity) is not None
        for identity in [wire_id, provider_id])
    bound = valid_bindings and provider_id in {f"chatcmpl-{wire_id}", f"cmpl-{wire_id}"}
    commit_times, records = [], []
    last_received, last_written, last_gpu, last_cohort = None, None, None, None
    commit_status = "absent"
    if extension is not None:
        if (not valid_bindings or not isinstance(extension, dict)
                or extension.get("schema") != "zerogravity.serving.request-token-metrics.v1"
                or extension.get("clock") != "request_monotonic_seconds"
                or extension.get("wire_request_id") != wire_id
                or extension.get("provider_response_id") != provider_id
                or extension.get("complete") is not True
                or type(extension.get("completion_tokens")) is not int
                or extension.get("completion_tokens") != count
                or not isinstance(extension.get("tokens"), list)
                or len(extension["tokens"]) != count or count is None or count > 512):
            raise ValueError("provider token metadata binding/count/clock mismatch")
        bound = True
        for index, token in enumerate(extension["tokens"]):
            if (not isinstance(token, dict) or type(token.get("index")) is not int
                    or token["index"] != index or index >= len(identities)
                    or type(token.get("token_id")) is not int or token["token_id"] != identities[index]):
                raise ValueError("provider token metadata differs from delivered token IDs/order")
            committed, received, written = (token.get("commit_observed_at_seconds"),
                token.get("output_received_at_seconds"), token.get("http_write_completed_at_seconds"))
            if (not number(committed, 0, 600) or not number(received, committed, 600)
                    or (written is not None and not number(written, received, 600))
                    or (commit_times and committed < commit_times[-1])
                    or (last_received is not None and received < last_received)
                    or (last_written is not None and received < last_written)
                    or (last_written is not None and written is not None and written < last_written)):
                raise ValueError("provider token metadata clock/order mismatch")
            last_received = received
            if written is not None:
                last_written = written
            gpu = token.get("gpu")
            if gpu is not None:
                if (not isinstance(gpu, dict) or type(gpu.get("producer_frontier")) is not int
                        or not 1 <= gpu["producer_frontier"] <= 0xFFFFFFFFFFFFFFFF
                        or (index and (last_gpu is None or gpu["producer_frontier"] != last_gpu + 1))):
                    raise ValueError("invalid/nonconsecutive GPU producer frontier")
                last_gpu = gpu["producer_frontier"]
                cohort = gpu.get("fused_cohort")
                if cohort is not None:
                    if (not isinstance(cohort, dict) or type(cohort.get("publication_sequence")) is not int
                            or not 1 <= cohort["publication_sequence"] <= 0xFFFFFFFFFFFFFFFF
                            or type(cohort.get("width")) is not int or cohort["width"] not in {2,3,4,5,6,7,8,16,32,64}
                            or (last_cohort is not None and cohort["publication_sequence"] <= last_cohort)):
                        raise ValueError("invalid/repeated native cohort publication observation")
                    last_cohort = cohort["publication_sequence"]
            elif last_gpu is not None:
                raise ValueError("GPU producer observation disappeared within one request")
            commit_times.append(committed)
            records.append(token)
        commit_status = "provider_bound_complete_commit_observations"
    complete_ids = bound and count is not None and len(identities) == count
    individual = complete_ids and all(len(group["token_ids"]) == 1 for group in groups)
    if aggregate is not None:
        if not isinstance(aggregate, dict):
            raise ValueError("invalid provider aggregate metrics")
        for key in ["time_to_first_token_ms", "generation_time_ms", "queue_time_ms", "mean_itl_ms", "tokens_per_second"]:
            value = aggregate.get(key)
            if value is not None and not number(value, 0, 1e12):
                raise ValueError("nonfinite/invalid provider aggregate metric")
    return {"status": "provider_bound_complete_ids" if complete_ids else "incomplete_or_unbound_ids",
        "token_ids": identities, "client_delivery_groups": groups,
        "client_delivery_status": "individual_token_ids_observed" if individual else "unresolved_token_groups_or_binding",
        "client_first_token_seconds": arrivals[0] if individual and arrivals else None,
        "client_token_delivery_intervals_seconds": [b-a for a,b in zip(arrivals, arrivals[1:])] if individual else None,
        "provider_commit_observation_status": commit_status,
        "provider_commit_observation_intervals_seconds": [b-a for a,b in zip(commit_times, commit_times[1:])] if commit_status != "absent" else None,
        "provider_first_commit_observed_seconds": commit_times[0] if commit_times else None,
        "provider_token_records": records, "provider_aggregate_metrics": aggregate,
        "semantics": "client parsed actual token-ID events; coalesced multi-ID groups have unresolved individual delivery; provider commit observations and mean ITL are distinct clocks/scopes; no independent physical/numerical proof"}


def request_kind_valid(kind: str, return_token_ids: bool) -> None:
    if kind not in REQUEST_KINDS:
        raise ValueError("unknown OpenAI request kind")
    if kind == "responses" and return_token_ids:
        raise ValueError("Responses does not expose the legacy return_token_ids extension")


def sse_events(response, started: float, timeout: float):
    """Bound both each assembled event and the complete received stream."""
    if response.headers.get_content_type() != "text/event-stream":
        raise ValueError("expected SSE content type")
    name, data, size, total = None, [], 0, 0
    while True:
        line = response.readline(MIB + 1)
        if time.monotonic() - started > timeout:
            raise TimeoutError("request deadline")
        total += len(line)
        if len(line) > MIB or total > MAX_SSE_BYTES:
            raise ValueError("SSE byte limit")
        if not line:
            if data:
                raise ValueError("truncated SSE event")
            return
        line = line.rstrip(b"\r\n")
        if not line:
            if data:
                yield name, b"\n".join(data)
            name, data, size = None, [], 0
        elif not line.startswith(b":"):
            field, _, value = line.partition(b":")
            if value.startswith(b" "):
                value = value[1:]
            if field == b"event":
                name = value.decode("utf-8")
            elif field == b"data":
                size += len(value) + 1
                if size > MIB:
                    raise ValueError("SSE event exceeds 1 MiB")
                data.append(value)


def usage_counts(usage: object, maximum: int, *, responses: bool = False):
    """Normalize only actual usage; absent optional legacy counts stay unknown."""
    if not isinstance(usage, dict):
        raise ValueError("invalid terminal usage")
    input_key, output_key = ("input_tokens", "output_tokens") if responses else ("prompt_tokens", "completion_tokens")
    output, inputs, total = usage.get(output_key), usage.get(input_key), usage.get("total_tokens")
    if type(output) is not int or not 0 <= output <= maximum:
        raise ValueError("invalid completion usage")
    for key, value in [(input_key, inputs), ("total_tokens", total)]:
        if (responses or key in usage) and (type(value) is not int or value < 0):
            raise ValueError("invalid input/total usage")
    if total is not None and (total < output or inputs is not None and total != inputs + output):
        raise ValueError("terminal token usage does not add up")
    details = usage.get(f"{input_key}_details")
    cached = None
    if details is not None:
        if not isinstance(details, dict):
            raise ValueError("invalid input usage details")
        cached = details.get("cached_tokens")
        if cached is not None and (type(cached) is not int or cached < 0 or inputs is None or cached > inputs):
            raise ValueError("invalid cached input usage")
    return output, inputs, total, cached


def provider_failure(code: str) -> str:
    if code in {"cancelled", "canceled", "client_closed"}:
        return "cancelled"
    if code in {"timeout", "deadline_exceeded", "request_timeout"}:
        return "timed_out"
    return "provider_error"


class ResponsesText:
    """One stateless, single assistant text output on the standard Responses wire.

    Do not silently skip reasoning, tools, images, other items or malformed
    lifecycle events. Terminal text must equal the actual observed deltas.
    """
    def __init__(self, model: str, maximum: int):
        self.model, self.maximum = model, maximum
        self.sequence, self.stage = 0, "new"
        self.response_id, self.item_id, self.item_status = None, None, None
        self.reason, self.failure = None, None
        self.usage = (None,) * 4

    def message(self, item, *, initial=False):
        if (not isinstance(item, dict) or item.get("type") != "message"
                or item.get("role") != "assistant" or not isinstance(item.get("id"), str)
                or not 1 <= len(item["id"]) <= 256):
            raise ValueError("expected a single assistant text item")
        if initial:
            if item.get("content") != [] or item.get("status") != "in_progress":
                raise ValueError("expected initially empty assistant item")
            self.item_id = item["id"]
        elif item["id"] != self.item_id:
            raise ValueError("Responses item identity changed")
        return item

    def check_text(self, text, digest):
        if not isinstance(text, str) or hashlib.sha256(text.encode()).digest() != digest.digest():
            raise ValueError("Responses terminal text differs from streamed deltas")

    def part(self, part, digest):
        if not isinstance(part, dict) or part.get("type") != "output_text":
            raise ValueError("unsupported Responses output part")
        self.check_text(part.get("text"), digest)

    def final_item(self, item, digest, status=None):
        item = self.message(item)
        if item.get("status") not in {"completed", "incomplete"} or (
                status is not None and item["status"] != status):
            raise ValueError("invalid Responses terminal item status")
        parts = item.get("content")
        if not isinstance(parts, list) or len(parts) != 1:
            raise ValueError("expected one terminal text part")
        self.part(parts[0], digest)

    def feed(self, event, name, digest):
        kind = event.get("type")
        if (not isinstance(kind, str) or name is not None and name != kind
                or self.stage == "terminal"
                or type(event.get("sequence_number")) is not int
                or event["sequence_number"] != self.sequence):
            raise ValueError("invalid Responses event type/order")
        self.sequence += 1
        if kind in {"response.created", "response.in_progress", "response.completed",
                    "response.incomplete", "response.failed", "response.cancelled"}:
            view = event.get("response")
            if (not isinstance(view, dict) or view.get("object") != "response"
                    or view.get("model") != self.model or not isinstance(view.get("id"), str)
                    or not 1 <= len(view["id"]) <= 256):
                raise ValueError("invalid Responses identity/model")
            status = view.get("status")
            if kind == "response.created":
                if self.stage != "new" or status != "in_progress":
                    raise ValueError("unexpected Responses creation")
                self.response_id, self.stage = view["id"], "created"
                return None
            if self.response_id != view["id"]:
                raise ValueError("Responses identity changed")
            if kind == "response.in_progress":
                if self.stage != "created" or status != "in_progress":
                    raise ValueError("unexpected Responses in-progress event")
                self.stage = "progress"
                return None
            if status != kind.removeprefix("response."):
                raise ValueError("Responses terminal status mismatch")
            if kind in {"response.failed", "response.cancelled"}:
                error = view.get("error")
                self.failure = ("cancelled" if status == "cancelled" else
                                str(error.get("code", "response_failed")) if isinstance(error, dict) else "response_failed")
                self.stage = "terminal"
                return None
            if self.stage != "item_done" or status != self.item_status:
                raise ValueError("Responses terminal before matching complete text item")
            items = view.get("output")
            if not isinstance(items, list) or len(items) != 1:
                raise ValueError("expected one terminal Responses output item")
            self.final_item(items[0], digest, status)
            if status == "completed":
                self.reason = "stop"
            else:
                details = view.get("incomplete_details")
                if not isinstance(details, dict) or details.get("reason") != "max_output_tokens":
                    self.failure = "response_incomplete"
                else:
                    self.reason = "length"
            self.usage = usage_counts(view.get("usage"), self.maximum, responses=True)
            self.stage = "terminal"
            return None
        if type(event.get("output_index")) is not int or event["output_index"] != 0:
            raise ValueError("unsupported Responses output index")
        if kind == "response.output_item.added" and self.stage in {"created", "progress"}:
            self.message(event.get("item"), initial=True)
            self.stage = "item"
            return None
        if kind == "response.output_item.done" and self.stage == "part_done":
            self.final_item(event.get("item"), digest)
            self.item_status = event["item"]["status"]
            self.stage = "item_done"
            return None
        if (event.get("item_id") != self.item_id
                or type(event.get("content_index")) is not int or event["content_index"] != 0):
            raise ValueError("invalid Responses item/content identity")
        if kind == "response.content_part.added" and self.stage == "item":
            self.part(event.get("part"), digest)
            self.stage = "text"
        elif kind == "response.output_text.delta" and self.stage == "text":
            delta = event.get("delta")
            if not isinstance(delta, str):
                raise ValueError("Responses delta is not text")
            return delta
        elif kind == "response.output_text.done" and self.stage == "text":
            self.check_text(event.get("text"), digest)
            self.stage = "text_done"
        elif kind == "response.content_part.done" and self.stage == "text_done":
            self.part(event.get("part"), digest)
            self.stage = "part_done"
        else:
            raise ValueError("unsupported or out-of-order Responses event")
        return None


def stream_one(url: str, model: str, prompt: str, max_tokens: int,
               timeout: float, key: str | None, *, request_id: str | None = None,
               return_token_ids: bool = False, request_kind: str = "chat") -> Outcome:
    request_kind_valid(request_kind, return_token_ids)
    if (type(max_tokens) is not int or not 1 <= max_tokens <= MAX_OUTPUT_TOKENS
            or not number(timeout, 1, MAX_REQUEST_SECONDS)):
        raise ValueError("bounded token/deadline limits")
    if return_token_ids and (max_tokens > MAX_WIRE_OUTPUT_TOKENS or timeout > MAX_WIRE_SECONDS):
        raise ValueError("wire token observations retain their original 512-token/600-second bounds")
    payload = {
        "model": model,
        "temperature": 0, "top_p": 1, "n": 1, "stream": True,
        "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
    }
    if request_kind == "responses":
        payload = dict(model=model, input=prompt, stream=True, store=False,
                       temperature=0, top_p=1, max_output_tokens=max_tokens)
    elif request_kind == "chat":
        payload["messages"] = [{"role": "user", "content": prompt}]
    else:
        payload["prompt"] = prompt
    if return_token_ids:
        payload["return_token_ids"] = True
    body = json.dumps(payload, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if request_id:
        headers["X-Request-ID"] = request_id
    route = {"chat": "/v1/chat/completions", "completions": "/v1/completions", "responses": "/v1/responses"}[request_kind]
    request = urllib.request.Request(url.rstrip("/") + route,
                                     data=body, headers=headers, method="POST")
    started = time.monotonic()
    ttft, previous, count, reason, status, provider_id, provider_code = (None,) * 7
    intervals, chunk_times = [], []
    input_tokens, total_tokens, cached_input_tokens = None, None, None
    responses = ResponsesText(model, max_tokens) if request_kind == "responses" else None
    ended, accepted, terminals, usages = False, False, 0, 0
    groups, extension, aggregate, observation = [], None, None, None
    data_events = 0
    output_hash = hashlib.sha256()

    def outcome(completed, classification, error):
        observed = observation
        if return_token_ids and observed is None:
            observed = {"status":"incomplete_response", "token_ids":[token for group in groups for token in group["token_ids"]],
                "client_delivery_groups":groups, "provider_aggregate_metrics":aggregate,
                "provider_commit_observation_status":"not_established"}
        return Outcome(completed, reason, time.monotonic() - started, ttft,
                       intervals, count, error, output_hash.hexdigest() if completed else None,
                       classification, status, accepted, provider_id, chunk_times, provider_code, observed,
                       input_tokens, total_tokens, cached_input_tokens)

    def observe_text(content, now):
        nonlocal ttft, previous
        if not isinstance(content, str):
            raise ValueError("SSE content is not text")
        if content:
            output_hash.update(content.encode())
            if ttft is None:
                ttft = now
            if previous is not None:
                intervals.append(now - previous)
            previous = now
            chunk_times.append(now)

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, accepted = response.status, response.status == 200
            if not accepted:
                raise ValueError(f"HTTP {status}")
            for name, text in sse_events(response, started, timeout):
                if text.strip() == b"[DONE]":
                    if responses is not None and responses.stage != "terminal":
                        raise ValueError("DONE before Responses terminal")
                    ended = True
                    break
                data_events += 1
                if data_events > max(2048, 4 * max_tokens + 16):
                    raise ValueError("too many bounded SSE data events")
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise ValueError("SSE event is not an object")
                if "error" in parsed or responses is not None and parsed.get("type") == "error":
                    error = parsed.get("error", parsed)
                    provider_code = str(error.get("code", "unknown")) if isinstance(error, dict) else "unknown"
                    return outcome(False, provider_failure(provider_code), f"provider:{provider_code}")
                if responses is not None:
                    content = responses.feed(parsed, name, output_hash)
                    provider_id = responses.response_id
                    if content is not None:
                        observe_text(content, time.monotonic() - started)
                    if responses.stage == "terminal":
                        reason = responses.reason
                        count, input_tokens, total_tokens, cached_input_tokens = responses.usage
                        provider_code = responses.failure
                    continue
                current = parsed.get("id")
                if current is not None:
                    if not isinstance(current, str) or not current or len(current) > 256:
                        raise ValueError("invalid SSE response ID")
                    if provider_id is not None and current != provider_id:
                        raise ValueError("SSE response ID changed")
                    provider_id = current
                choices = parsed.get("choices", [])
                now = time.monotonic() - started
                if parsed.get("zerogravity_token_metrics") is not None:
                    if extension is not None:
                        raise ValueError("duplicate final token metadata")
                    extension = parsed["zerogravity_token_metrics"]
                if parsed.get("metrics") is not None:
                    if aggregate is not None:
                        raise ValueError("duplicate final provider aggregate metrics")
                    aggregate = parsed["metrics"]
                if not isinstance(choices, list):
                    raise ValueError("invalid SSE choices")
                for choice in choices:
                    if not isinstance(choice, dict) or terminals:
                        raise ValueError("invalid/post-terminal SSE choice")
                    if return_token_ids and choice.get("token_ids") is not None:
                        ids = choice["token_ids"]
                        if (type(choice.get("index")) is not int or choice["index"] != 0 or not isinstance(ids, list) or len(ids) > max_tokens
                                or any(type(token) is not int or not 0 <= token <= 0xFFFFFFFF for token in ids)):
                            raise ValueError("invalid actual token IDs/choice")
                        if ids:
                            groups.append(dict(token_ids=ids, client_received_at_seconds=now))
                            if sum(len(group["token_ids"]) for group in groups) > max_tokens:
                                raise ValueError("too many actual token IDs")
                    delta = choice.get("delta")
                    content = delta.get("content", "") if isinstance(delta, dict) else choice.get("text", "")
                    if content:
                        observe_text(content, now)
                    if choice.get("finish_reason") is not None:
                        reason = choice["finish_reason"]
                        if not isinstance(reason, str) or not reason or len(reason) > 64:
                            raise ValueError("invalid terminal finish reason")
                        terminals += 1
                usage = parsed.get("usage")
                if usage is not None:
                    usages += 1
                    if usages > 1:
                        raise ValueError("duplicate terminal usage")
                    count, input_tokens, total_tokens, cached_input_tokens = usage_counts(usage, max_tokens)
        if responses is not None:
            if responses.stage != "terminal":
                raise ValueError("missing Responses terminal")
            if provider_code is not None:
                return outcome(False, provider_failure(provider_code), f"provider:{provider_code}")
        elif not ended or terminals != 1:
            raise ValueError("missing/duplicate SSE terminal choice or DONE")
        if return_token_ids:
            observation = wire_token_observation(groups, extension, aggregate, request_id, provider_id, count, max_tokens)
        return outcome(True, "completed", None)
    except urllib.error.HTTPError as exc:
        status = exc.code
        kind = ("rejected_429" if status == 429 else "rejected_503" if status == 503 else
                "cancelled" if status == 499 else "timed_out" if status in {408, 504} else "http_error")
        return outcome(False, kind, f"HTTP{status}")
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError, TypeError, KeyError) as exc:
        cause = getattr(exc, "reason", exc)
        kind = "timed_out" if isinstance(cause, TimeoutError) else (
            "protocol_error" if isinstance(exc, (ValueError, TypeError, KeyError)) else "transport_error")
        return outcome(False, kind, type(exc).__name__)


def snapshot(url: str | None, key: str | None) -> dict | None:
    if url is None:
        return None
    parsed = urllib.parse.urlsplit(url)
    try:
        local = ipaddress.ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        local = False
    if parsed.scheme != "http" or not local or parsed.username or parsed.password or parsed.fragment:
        raise ValueError("snapshot URL requires literal loopback HTTP without credentials/fragment")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *_args, **_kwargs):
            raise ValueError("provider snapshot redirects are refused")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(urllib.request.Request(url, headers=headers), timeout=5) as response:
            raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError("snapshot exceeds 1 MiB")
            return {"ok": True, "url": url, "value": json.loads(raw)}
    except (OSError, ValueError) as exc:
        return {"ok": False, "url": url, "error": type(exc).__name__}


def validate_token_trace(trace: object, records: list[dict], run_id: str) -> dict:
    """v1 handshake, not independent physical/source attestation.

    Envelope: schema=zerogravity.serving.token-trace.v1, exact run_id,
    clock=provider_monotonic_seconds, event_semantics=committed_output_token.
    requests[]: request_id, wire_request_id, provider_response_id, complete=true,
    tokens[]. Tokens require contiguous index, u32 token_id, committed=true,
    nondecreasing committed_at_seconds; count equals terminal completion usage.
    Provider clock differences give ITL only, never client TTFT.
    """
    result = dict(status="absent", trust="provider_claim_not_independent_commit_or_source_proof",
                  requests={}, errors=[], intervals_seconds=[])
    if trace is None:
        return result
    try:
        if (not isinstance(trace, dict) or trace.get("schema") != "zerogravity.serving.token-trace.v1"
                or trace.get("run_id") != run_id or trace.get("clock") != "provider_monotonic_seconds"
                or trace.get("event_semantics") != "committed_output_token"
                or not isinstance(trace.get("requests"), list) or len(trace["requests"]) > 1024):
            raise ValueError("token trace envelope/run/clock/semantics mismatch")
        expected = {r["request_id"]: r for r in records}
        indexed = {}
        for entry in trace["requests"]:
            if not isinstance(entry, dict):
                raise ValueError("token trace request is not an object")
            identity = entry.get("request_id")
            if not isinstance(identity, str) or identity not in expected or identity in indexed:
                raise ValueError("foreign/duplicate token trace request")
            indexed[identity] = entry
        for identity, record in expected.items():
            if not record["completed"]:
                continue
            entry = indexed.get(identity)
            tokens = entry.get("tokens") if entry else None
            if (entry is None or entry.get("complete") is not True
                    or entry.get("wire_request_id") != record["wire_request_id"]
                    or not record["provider_response_id"]
                    or entry.get("provider_response_id") != record["provider_response_id"]
                    or not isinstance(tokens, list) or record["usage_reported_completion_tokens"] != len(tokens)):
                result["errors"].append(f"{identity}: incomplete/binding/count mismatch")
                continue
            times, ids = [], []
            for index, token in enumerate(tokens):
                if (not isinstance(token, dict) or token.get("index") != index
                        or isinstance(token.get("index"), bool) or not isinstance(token.get("token_id"), int)
                        or isinstance(token.get("token_id"), bool) or not 0 <= token["token_id"] <= 0xffffffff
                        or token.get("committed") is not True
                        or not number(token.get("committed_at_seconds"), 0, 1e15)
                        or (times and token["committed_at_seconds"] < times[-1])):
                    raise ValueError(f"{identity}: token order/ID/commit/clock mismatch")
                times.append(float(token["committed_at_seconds"]))
                ids.append(token["token_id"])
            intervals = [b - a for a, b in zip(times, times[1:])]
            result["requests"][identity] = dict(token_ids=ids, intervals_seconds=intervals)
            result["intervals_seconds"].extend(intervals)
        complete = sum(r["completed"] for r in records)
        result["status"] = ("provider_bound_complete" if complete > 0 and len(result["requests"]) == complete
                            else "incomplete")
    except (ValueError, TypeError, KeyError) as exc:
        result["status"] = "invalid"
        result["errors"].append(str(exc))
        result["requests"], result["intervals_seconds"] = {}, []
    return result


def bench(url: str, model: str, prompt: str, count: int, concurrency: int,
          max_tokens: int, timeout: float, key: str | None, *, workload: list[dict] | None = None,
          ttft_slo_seconds: float | None = None, chunk_slo_seconds: float | None = None,
          itl_slo_seconds: float | None = None, token_trace: object = None,
          token_trace_path: str | None = None, snapshot_url: str | None = None,
          run_id: str | None = None, max_pending: int | None = None,
          launch_deadline_seconds: float | None = None,
          return_token_ids: bool = False, request_kind: str = "chat",
          closed_loop_workload: bool = False) -> dict:
    if not 1 <= count <= 1024 or not 1 <= concurrency <= min(64, count):
        raise ValueError("bounded requests/concurrency required (1..1024, 1..64)")
    if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_OUTPUT_TOKENS or not number(timeout, 1, MAX_REQUEST_SECONDS):
        raise ValueError("bounded token/deadline limits")
    request_kind_valid(request_kind, return_token_ids)
    for bound in [ttft_slo_seconds, chunk_slo_seconds, itl_slo_seconds, launch_deadline_seconds]:
        if bound is not None and not number(bound, .000001, 600):
            raise ValueError("positive SLO/deadline <=600 seconds required")
    if token_trace is not None and token_trace_path is not None:
        raise ValueError("choose a token trace object or path")
    run_id = run_id or uuid.uuid4().hex
    if not label(run_id):
        raise ValueError("invalid bounded run ID")
    pending_limit = max_pending if max_pending is not None else min(count, concurrency + 64)
    if not concurrency <= pending_limit <= 1024:
        raise ValueError("max pending must be concurrency..1024")
    if workload is not None:
        items = workload_records(workload, max_tokens)
        if len(items) != count:
            raise ValueError("workload count differs from offered count")
        if closed_loop_workload and any(item["arrival_seconds"] != 0 for item in items):
            raise ValueError("closed-loop workload cannot contain scheduled nonzero arrivals")
        mode = "closed_loop_bounded_concurrency" if closed_loop_workload else "open_loop_scheduled_arrivals"
    else:
        prompt_bytes = len(prompt.encode()) if isinstance(prompt, str) else 0
        if (not prompt_bytes or prompt_bytes > MAX_PROMPT_BYTES
                or prompt_bytes * count > MAX_WORKLOAD_PROMPT_BYTES):
            raise ValueError("nonempty prompt up to 512 KiB and workload up to 32 MiB required")
        items = [dict(request_id=f"request-{i}", prompt=prompt, arrival_seconds=0., tenant="default",
                      max_tokens=max_tokens, input_index=i) for i in range(count)]
        mode = "closed_loop_bounded_concurrency"
    if return_token_ids and (timeout > MAX_WIRE_SECONDS
            or any(item["max_tokens"] > MAX_WIRE_OUTPUT_TOKENS for item in items)):
        raise ValueError("wire token observations retain their original 512-token/600-second bounds")
    before = snapshot(snapshot_url, key)
    began = time.monotonic()
    records = []

    def make_record(item, out, offered, submitted, dispatched, wire_id):
        backlog = max(0., dispatched - offered)
        ttft = None if out.ttft is None else backlog + out.ttft
        chunks = out.itls
        ttft_met = None if ttft_slo_seconds is None else ttft is not None and ttft <= ttft_slo_seconds
        chunk_met = None if chunk_slo_seconds is None or not chunks else max(chunks) <= chunk_slo_seconds
        return dict(request_id=item["request_id"], wire_request_id=wire_id, tenant=item["tenant"],
                    input_index=item["input_index"], prompt_sha256=hashlib.sha256(item["prompt"].encode()).hexdigest(),
                    max_tokens=item["max_tokens"], offered_at_seconds=offered, submitted_at_seconds=submitted,
                    dispatched_at_seconds=dispatched, client_backlog_seconds=backlog,
                    service_elapsed_seconds=out.elapsed, elapsed_seconds=backlog + out.elapsed,
                    ttft_seconds=ttft, service_ttft_seconds=out.ttft,
                    sse_chunk_times_from_dispatch_seconds=out.chunk_times, sse_chunk_intervals_seconds=chunks,
                    ttft_slo_met=ttft_met, chunk_slo_met=chunk_met, completed=out.completed,
                    classification=out.classification, http_status=out.http_status, http_accepted=out.http_accepted,
                    http_attempted=out.classification not in {"client_overload", "launch_deadline"},
                    finish_reason=out.finish_reason, provider_response_id=out.provider_response_id,
                    provider_error_code=out.provider_error_code, usage_reported_completion_tokens=out.tokens,
                    usage_reported_input_tokens=out.input_tokens, usage_reported_total_tokens=out.total_tokens,
                    usage_reported_cached_input_tokens=out.cached_input_tokens,
                    error=out.error, output_sha256=out.output_sha256,
                    wire_token_observation=out.token_observation)

    def execute(item, submitted, planned):
        dispatched = time.monotonic() - began
        offered = dispatched if planned is None else planned
        wire_id = f"{run_id}:{item['request_id']}"
        if planned is not None and launch_deadline_seconds is not None and dispatched - planned >= launch_deadline_seconds:
            out = Outcome(False, None, 0, None, [], None, "launch_deadline", classification="launch_deadline")
        else:
            out = stream_one(url, model, item["prompt"], item["max_tokens"], timeout, key, request_id=wire_id,
                             return_token_ids=return_token_ids, request_kind=request_kind)
        return make_record(item, out, offered, submitted, dispatched, wire_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        if workload is None or closed_loop_workload:
            remaining, pending = iter(items), set()
            for _ in range(concurrency):
                pending.add(pool.submit(execute, next(remaining), time.monotonic() - began, None))
            while pending:
                done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    records.append(future.result())
                    item = next(remaining, None)
                    if item is not None:
                        pending.add(pool.submit(execute, item, time.monotonic() - began, None))
        else:
            pending = set()
            for item in sorted(items, key=lambda r: (r["arrival_seconds"], r["input_index"])):
                delay = began + item["arrival_seconds"] - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                done = {f for f in pending if f.done()}
                records.extend(f.result() for f in done)
                pending -= done
                submitted = time.monotonic() - began
                if len(pending) >= pending_limit:
                    out = Outcome(False, None, 0, None, [], None, "client_pending_limit", classification="client_overload")
                    records.append(make_record(item, out, item["arrival_seconds"], submitted, submitted,
                                               f"{run_id}:{item['request_id']}"))
                else:
                    pending.add(pool.submit(execute, item, submitted, item["arrival_seconds"]))
            records.extend(f.result() for f in concurrent.futures.as_completed(pending))
    elapsed = time.monotonic() - began
    records.sort(key=lambda r: r["input_index"])
    after = snapshot(snapshot_url, key)
    if token_trace_path:
        token_trace = strict_json(token_trace_path)
    trace = validate_token_trace(token_trace, records, run_id)
    completed = [r for r in records if r["completed"]]
    known = sum(r["usage_reported_completion_tokens"] for r in completed if r["usage_reported_completion_tokens"] is not None)
    unknown = sum(r["usage_reported_completion_tokens"] is None for r in completed)

    def usage_total(field):
        values = [r[field] for r in completed]
        return sum(values) if values and all(v is not None for v in values) else None

    errors, classes = {}, {}
    for row in records:
        classes[row["classification"]] = classes.get(row["classification"], 0) + 1
        if row["error"]:
            errors[row["error"]] = errors.get(row["error"], 0) + 1
    proxy = [r for r in completed if r["ttft_slo_met"] is True and r["chunk_slo_met"] is True]
    trace_ready, true_slo = trace["status"] == "provider_bound_complete", []
    for row in records:
        evidence = trace["requests"].get(row["request_id"])
        row["provider_token_trace_complete"] = evidence is not None
        row["provider_token_itl_slo_met"] = (None if evidence is None or itl_slo_seconds is None else
                                            all(x <= itl_slo_seconds for x in evidence["intervals_seconds"]))
        if row["completed"] and row["ttft_slo_met"] is True and row["provider_token_itl_slo_met"] is True:
            true_slo.append(row)
    slo_configured = ttft_slo_seconds is not None and itl_slo_seconds is not None
    trace_tokens = sum(r["usage_reported_completion_tokens"] for r in true_slo)
    individual_rows, commit_rows, delivery_slo = [], [], []
    for row in completed:
        observed = row["wire_token_observation"] or {}
        individual = observed.get("client_delivery_status") == "individual_token_ids_observed"
        commit = observed.get("provider_commit_observation_status") == "provider_bound_complete_commit_observations"
        first = observed.get("client_first_token_seconds")
        row["client_token_ttft_seconds"] = row["client_backlog_seconds"] + first if first is not None else None
        row["client_token_itl_slo_met"] = (all(x <= itl_slo_seconds for x in observed["client_token_delivery_intervals_seconds"])
            if individual and itl_slo_seconds is not None else None)
        if individual:
            individual_rows.append(row)
            if (ttft_slo_seconds is not None and row["client_token_ttft_seconds"] is not None
                    and row["client_token_ttft_seconds"] <= ttft_slo_seconds and row["client_token_itl_slo_met"] is True):
                delivery_slo.append(row)
        if commit:
            commit_rows.append(row)
    fairness = []
    for tenant in sorted({r["tenant"] for r in records}):
        rows = [r for r in records if r["tenant"] == tenant]
        good = [r for r in rows if r["completed"]]
        fairness.append(dict(tenant=tenant, offered_requests=len(rows), completed_requests=len(good),
            completion_fraction=len(good) / len(rows),
            http_accepted_requests=sum(r["http_accepted"] for r in rows),
            unsuccessful_requests=len(rows) - len(good),
            http_429_requests=sum(r["http_status"] == 429 for r in rows),
            http_503_requests=sum(r["http_status"] == 503 for r in rows),
            cancelled_requests=sum(r["classification"] == "cancelled" for r in rows),
            timed_out_requests=sum(r["classification"] == "timed_out" for r in rows),
            latency_p95_seconds=percentile([r["elapsed_seconds"] for r in good], .95),
            ttft_p95_seconds=percentile([r["ttft_seconds"] for r in good if r["ttft_seconds"] is not None], .95),
            interpretation="workload_labels_not_authenticated_server_tenants"))
    return {
        "schema": "zerogravity.serving.benchmark.v2", "run_id": run_id, "endpoint": url.rstrip("/"),
        "model": model, "request_kind": request_kind, "concurrency": concurrency, "arrival_mode": mode, "max_pending": pending_limit,
        "launch_deadline_seconds": launch_deadline_seconds, "offered_requests": count,
        "completed_requests": len(completed), "http_accepted_requests": sum(r["http_accepted"] for r in records),
        "http_429_requests": sum(r["http_status"] == 429 for r in records),
        "http_503_requests": sum(r["http_status"] == 503 for r in records),
        "rejected_requests": sum(r["classification"] in {"rejected_429", "rejected_503", "http_error"} for r in records),
        "cancelled_requests": classes.get("cancelled", 0), "timed_out_requests": classes.get("timed_out", 0),
        "client_overload_requests": classes.get("client_overload", 0), "launch_deadline_requests": classes.get("launch_deadline", 0),
        "unsuccessful_requests": count - len(completed), "classifications": classes, "errors": errors,
        "output_sha256_by_request": [r["output_sha256"] for r in records], "wall_seconds": round(elapsed, 5),
        "offered_window_seconds": elapsed,
        "admission_accounting": "HTTP_status_only_server_admission_requires_provider_trace",
        "denominator": "all_scheduled_offers_through_last_completion_including_client_overload_and_timeouts",
        "latency_p50_seconds": percentile([r["elapsed_seconds"] for r in completed], .50),
        "latency_p95_seconds": percentile([r["elapsed_seconds"] for r in completed], .95),
        "ttft_p50_seconds": percentile([r["ttft_seconds"] for r in completed if r["ttft_seconds"] is not None], .50),
        "ttft_p95_seconds": percentile([r["ttft_seconds"] for r in completed if r["ttft_seconds"] is not None], .95),
        "sse_chunk_interval_p95_seconds": percentile([x for r in completed for x in r["sse_chunk_intervals_seconds"]], .95),
        "usage_reported_completion_tokens": known, "completions_without_usage": unknown,
        "usage_reported_input_tokens": usage_total("usage_reported_input_tokens"),
        "usage_reported_total_tokens": usage_total("usage_reported_total_tokens"),
        "usage_reported_cached_input_tokens": usage_total("usage_reported_cached_input_tokens"),
        "length_limited_requests": sum(r["finish_reason"] == "length" for r in completed),
        "reported_tokens_per_offered_second": round(known / elapsed, 4) if elapsed > 0 and not unknown else None,
        "proxy_slo": {"semantics": "TTFT_and_SSE_chunks_not_token_ITL_or_qualified_goodput",
                      "ttft_limit_seconds": ttft_slo_seconds, "chunk_limit_seconds": chunk_slo_seconds,
                      "requests_meeting_both": len(proxy),
                      "usage_tokens_meeting_both": sum(r["usage_reported_completion_tokens"] or 0 for r in proxy)},
        "provider_token_trace": trace,
        "wire_token_metrics": {"requested":return_token_ids,
            "completed_requests_with_individual_token_delivery":len(individual_rows),
            "completed_requests_with_provider_commit_observations":len(commit_rows),
            "client_token_ttft_p50_seconds":percentile([r["client_token_ttft_seconds"] for r in individual_rows if r["client_token_ttft_seconds"] is not None], .50),
            "client_token_ttft_p95_seconds":percentile([r["client_token_ttft_seconds"] for r in individual_rows if r["client_token_ttft_seconds"] is not None], .95),
            "client_token_delivery_itl_p50_seconds":percentile([x for r in individual_rows for x in r["wire_token_observation"]["client_token_delivery_intervals_seconds"]], .50),
            "client_token_delivery_itl_p95_seconds":percentile([x for r in individual_rows for x in r["wire_token_observation"]["client_token_delivery_intervals_seconds"]], .95),
            "provider_commit_observed_itl_p95_seconds":percentile([x for r in commit_rows for x in r["wire_token_observation"]["provider_commit_observation_intervals_seconds"]], .95),
            "client_token_delivery_slo_requests":len(delivery_slo) if slo_configured else None,
            "client_token_delivery_slo_usage_tokens_per_offered_second":sum(r["usage_reported_completion_tokens"] for r in delivery_slo) / elapsed if slo_configured and elapsed > 0 else None,
            "qualified_source_correct_slo_goodput":None,
            "semantics":"actual single-ID delivery events, not content chunks; server aggregate mean ITL and provider commit observations remain separate; unresolved/coalesced/absent IDs cannot establish individual token ITL"},
        "provider_reported_true_token_itl_p95_seconds": percentile(trace["intervals_seconds"], .95) if trace_ready else None,
        "provider_trace_slo": {"ttft_limit_seconds": ttft_slo_seconds, "token_itl_limit_seconds": itl_slo_seconds,
            "status": "provider_bound_complete" if trace_ready and slo_configured else "not_established",
            "requests_meeting_both": len(true_slo) if trace_ready and slo_configured else None,
            "provider_reported_committed_tokens_per_offered_second": trace_tokens / elapsed if trace_ready and slo_configured and elapsed > 0 else None,
            "qualified_source_correct_slo_goodput": None},
        "fairness_by_workload_tenant": fairness,
        "provider_snapshots": {"before": before, "after": after,
            "interpretation": "raw_provider_JSON_not_independent_physical_memory_or_dispatch_proof"},
        "requests": records, "numerical_source_equivalence": "not_verified", "fused_kernels_or_vllm_parity": "not_inferred",
        "note": "TTFT is first nonempty text delta; SSE chunks do not establish token ITL. Completed includes valid length-limited terminals. Provider traces require independent commit/source qualification.",
    }


def self_test() -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import copy
    groups = [dict(token_ids=[4],client_received_at_seconds=.1),dict(token_ids=[5],client_received_at_seconds=.3)]
    metadata = dict(schema="zerogravity.serving.request-token-metrics.v1", clock="request_monotonic_seconds",
        wire_request_id="run:request",provider_response_id="chatcmpl-zg-1",complete=True,completion_tokens=2,
        tokens=[dict(index=i,token_id=4+i,commit_observed_at_seconds=.01+i*.01,
            output_received_at_seconds=.04+i*.1,http_write_completed_at_seconds=.1+i*.2) for i in range(2)])
    observed = wire_token_observation(groups,metadata,{"mean_itl_ms":99},"run:request","chatcmpl-zg-1",2,2)
    assert observed["status"] == "provider_bound_complete_ids"
    assert abs(observed["client_token_delivery_intervals_seconds"][0]-.2) < 1e-9
    assert abs(observed["provider_commit_observation_intervals_seconds"][0]-.01) < 1e-9
    assert observed["provider_aggregate_metrics"]["mean_itl_ms"] == 99
    gpu_metadata = copy.deepcopy(metadata)
    for index,record in enumerate(gpu_metadata["tokens"]):
        record["gpu"] = dict(producer_frontier=7+index,
            fused_cohort=dict(publication_sequence=2+index,width=2))
    gpu_observed = wire_token_observation(groups,gpu_metadata,None,"run:request","chatcmpl-zg-1",2,2)
    assert gpu_observed["provider_token_records"][1]["gpu"]["producer_frontier"] == 8
    for width in (3,5,6,7,16,32,64):
        wide = copy.deepcopy(gpu_metadata)
        for token in wide["tokens"]:
            token["gpu"]["fused_cohort"]["width"] = width
        assert wire_token_observation(groups,wide,None,"run:request","chatcmpl-zg-1",2,2)["provider_token_records"][1]["gpu"]["fused_cohort"]["width"] == width
    for field,value in [("producer_frontier",7),("producer_frontier",True),("fused_cohort",dict(publication_sequence=2,width=2)),("fused_cohort",dict(publication_sequence=3,width=True)),("fused_cohort",dict(publication_sequence=3,width=9))]:
        bad = copy.deepcopy(gpu_metadata);bad["tokens"][1]["gpu"][field]=value
        try:
            wire_token_observation(groups,bad,None,"run:request","chatcmpl-zg-1",2,2)
            raise AssertionError("invalid/repeated GPU producer observation accepted")
        except ValueError:
            pass
    for count in [True,-1,3,1.5]:
        try:
            wire_token_observation(groups,None,None,"run:request","chatcmpl-run:request",count,2)
            raise AssertionError("invalid token usage accepted")
        except ValueError:
            pass
    coalesced = wire_token_observation([dict(token_ids=[4,5],client_received_at_seconds=.3)],metadata,None,"run:request","chatcmpl-zg-1",2,2)
    assert coalesced["client_token_delivery_intervals_seconds"] is None
    assert coalesced["client_delivery_status"] == "unresolved_token_groups_or_binding"
    vllm = wire_token_observation(groups,None,{"mean_itl_ms":99},"run:request","chatcmpl-run:request",2,2)
    assert vllm["client_delivery_status"] == "individual_token_ids_observed"
    assert vllm["provider_commit_observation_intervals_seconds"] is None
    missing = wire_token_observation([],None,None,"run:request","chatcmpl-run:request",2,2)
    assert missing["client_token_delivery_intervals_seconds"] is None
    for field,value in [("wire_request_id","foreign"),("provider_response_id","foreign"),("completion_tokens",1),("clock","wallclock")]:
        bad = copy.deepcopy(metadata); bad[field]=value
        try:
            wire_token_observation(groups,bad,None,"run:request","chatcmpl-zg-1",2,2)
            raise AssertionError("foreign/incomplete metadata accepted")
        except ValueError:
            pass
    for wire,provider in [(None,None),("", ""),("run:request",None),(None,"chatcmpl-zg-1")]:
        bad = copy.deepcopy(metadata); bad["wire_request_id"]=wire;bad["provider_response_id"]=provider
        try:
            wire_token_observation(groups,bad,None,wire,provider,2,2)
            raise AssertionError("null/empty identity promoted to bound evidence")
        except ValueError:
            pass
    for field,value in [("index",0),("token_id",6),("commit_observed_at_seconds",-.1),("output_received_at_seconds",.001),("output_received_at_seconds",.03),("output_received_at_seconds",.05),("http_write_completed_at_seconds",.001)]:
        bad = copy.deepcopy(metadata); bad["tokens"][1][field]=value
        try:
            wire_token_observation(groups,bad,None,"run:request","chatcmpl-zg-1",2,2)
            raise AssertionError("invalid token record accepted")
        except ValueError:
            pass
    for invalid_id in [-1,0x100000000,True,1.5]:
        try:
            wire_token_observation([dict(token_ids=[invalid_id],client_received_at_seconds=.1)],None,None,"r","chatcmpl-r",1,1)
            raise AssertionError("invalid token ID accepted")
        except ValueError:
            pass

    def response_events(prompt, identity):
        output = dict(type="output_text", text="hello!", annotations=[])
        item = dict(type="message", role="assistant", id="msg_" + identity, status="incomplete",
                    content=[output])
        view = dict(object="response", model="fixture", id="resp_" + identity,
                    status="in_progress", output=[], usage=None)
        part = dict(item_id=item["id"], output_index=0, content_index=0)
        events = [
            dict(type="response.created", response=view),
            dict(type="response.in_progress", response=view),
            dict(type="response.output_item.added", output_index=0,
                 item=dict(item, status="in_progress", content=[])),
            dict(type="response.content_part.added", part=dict(output, text=""), **part),
            dict(type="response.output_text.delta", delta="hello", **part),
            dict(type="response.output_text.delta", delta="!", **part),
            dict(type="response.output_text.done", text="hello!", **part),
            dict(type="response.content_part.done", part=output, **part),
            dict(type="response.output_item.done", output_index=0, item=item),
            dict(type="response.incomplete", response=dict(view, status="incomplete", output=[item],
                incomplete_details=dict(reason="max_output_tokens"),
                usage=dict(input_tokens=5, output_tokens=2, total_tokens=7,
                           input_tokens_details=dict(cached_tokens=1)))),
        ]
        events = copy.deepcopy(events)
        if prompt == "stop":
            events[-1]["type"] = "response.completed"
            events[-1]["response"].update(status="completed", incomplete_details=None)
            events[-1]["response"]["output"][0]["status"] = "completed"
            events[8]["item"]["status"] = "completed"
        elif prompt == "missing-terminal":
            events.pop()
        elif prompt == "wrong-id":
            events[-1]["response"]["id"] = "foreign"
        elif prompt == "wrong-text":
            events[-1]["response"]["output"][0]["content"][0]["text"] = "different"
        elif prompt == "wrong-usage":
            events[-1]["response"]["usage"]["total_tokens"] = 1
        elif prompt == "wrong-item-status":
            events[8]["item"] = dict(events[8]["item"], status="completed")
        elif prompt == "wrong-item":
            events[5]["item_id"] = "foreign"
        elif prompt == "post-terminal":
            events.append(events[-1].copy())
        elif prompt == "tool":
            events[2]["item"]["type"] = "function_call"
        elif prompt in {"failed", "cancelled"}:
            events = events[:5] + [dict(type="response." + prompt,
                response=dict(view, status=prompt, error=dict(code="server_error") if prompt == "failed" else None))]
        for sequence, event in enumerate(events):
            event["sequence_number"] = sequence
        if prompt == "wrong-sequence":
            events[5]["sequence_number"] += 1
        return events

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["model"] == "fixture"
            if self.path == "/v1/responses":
                assert body == dict(model="fixture", input=body["input"], stream=True, store=False,
                                    temperature=0, top_p=1, max_output_tokens=2)
                prompt = body["input"]
            elif self.path == "/v1/completions":
                prompt = body["prompt"]
            else:
                assert self.path == "/v1/chat/completions"
                prompt = body["messages"][0]["content"]
            if prompt in {"reject429", "reject503", "cancel499"}:
                self.send_error(int(prompt[-3:]))
                return
            if prompt == "slow":
                time.sleep(.05)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            if self.path == "/v1/responses":
                try:
                    for event in response_events(prompt, self.headers.get("X-Request-ID", "fixture")):
                        # Named events and multiline data use the same
                        # bounded SSE reader as legacy.
                        name = "wrong" if prompt == "wrong-event" else event["type"]
                        self.wfile.write(f"event: {name}\n".encode())
                        if prompt == "stop":
                            for line in json.dumps(event, indent=2).splitlines():
                                self.wfile.write(b"data: " + line.encode() + b"\n")
                            self.wfile.write(b"\n")
                        else:
                            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # Invalid-event cases deliberately stop reading.
                self.close_connection = True
                return
            chunks = [
                {"id": self.headers.get("X-Request-ID"), "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": "!"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
                {"choices": [], "usage": {"completion_tokens": 2}},
            ]
            if self.path == "/v1/completions":
                for chunk in chunks:
                    for choice in chunk["choices"]:
                        choice["text"] = choice.pop("delta").get("content", "")
            if body.get("return_token_ids"):
                wire = self.headers["X-Request-ID"]
                provider = f"chatcmpl-{wire}"
                for chunk in chunks:
                    chunk["id"] = provider
                chunks[0]["choices"][0]["delta"]["content"] = ""
                chunks[1]["choices"][0]["delta"]["content"] = "é"
                chunks[0]["choices"][0]["token_ids"] = [4]
                chunks[1]["choices"][0]["token_ids"] = [5]
                if prompt == "boolindex":
                    chunks[0]["choices"][0]["index"] = False
                chunks[3]["metrics"] = {"mean_itl_ms":99}
            try:
                for chunk in chunks:
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                # The invalid-index fixture deliberately closes its stream early.
                if prompt != "boolindex":
                    raise
            self.close_connection = True

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    task = threading.Thread(target=server.serve_forever, daemon=True)
    task.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        result = bench(endpoint, "fixture", "hello", 4, 2, 2, 8, None, ttft_slo_seconds=8, chunk_slo_seconds=8)
        assert result["offered_requests"] == result["completed_requests"] == 4
        assert result["http_accepted_requests"] == 4 and result["reported_tokens_per_offered_second"] is not None
        assert len(set(result["output_sha256_by_request"])) == 1
        assert result["proxy_slo"]["requests_meeting_both"] == 4
        assert result["provider_trace_slo"]["status"] == "not_established"
        assert result["provider_reported_true_token_itl_p95_seconds"] is None
        assert result["usage_reported_input_tokens"] is None
        for kind in ["completions", "responses"]:
            other = bench(endpoint, "fixture", "hello", 4, 2, 2, 8, None, request_kind=kind)
            assert other["request_kind"] == kind
            assert other["completed_requests"] == other["length_limited_requests"] == 4, other
            assert other["output_sha256_by_request"] == result["output_sha256_by_request"]
            assert other["usage_reported_completion_tokens"] == 8
            assert other["wire_token_metrics"]["completed_requests_with_individual_token_delivery"] == 0
            if kind == "responses":
                assert other["usage_reported_input_tokens"] == 20
                assert other["usage_reported_total_tokens"] == 28
                assert other["usage_reported_cached_input_tokens"] == 4
        stopped = stream_one(endpoint, "fixture", "stop", 2, 8, None, request_kind="responses")
        assert stopped.completed and stopped.finish_reason == "stop" and stopped.tokens == 2
        for prompt in ["missing-terminal", "wrong-id", "wrong-text", "wrong-usage", "wrong-item",
                       "post-terminal", "tool", "wrong-sequence", "wrong-event", "wrong-item-status", "failed", "cancelled"]:
            out = stream_one(endpoint, "fixture", prompt, 2, 8, None, request_kind="responses")
            expected = {"failed": "provider_error", "cancelled": "cancelled"}.get(prompt, "protocol_error")
            assert not out.completed and out.output_sha256 is None and out.classification == expected, (prompt, out)
        try:
            bench(endpoint, "fixture", "hello", 1, 1, 2, 8, None,
                  request_kind="responses", return_token_ids=True)
            raise AssertionError("Responses legacy diagnostic extension accepted")
        except ValueError:
            pass
        actual_ids = bench(endpoint,"fixture","wire",1,1,2,8,None,return_token_ids=True,
            ttft_slo_seconds=8,itl_slo_seconds=8)
        assert actual_ids["wire_token_metrics"]["completed_requests_with_individual_token_delivery"] == 1
        assert actual_ids["wire_token_metrics"]["completed_requests_with_provider_commit_observations"] == 0
        assert actual_ids["requests"][0]["wire_token_observation"]["token_ids"] == [4,5]
        assert actual_ids["wire_token_metrics"]["client_token_delivery_slo_requests"] == 1
        assert actual_ids["wire_token_metrics"]["qualified_source_correct_slo_goodput"] is None
        assert actual_ids["requests"][0]["client_token_ttft_seconds"] <= actual_ids["requests"][0]["ttft_seconds"]
        bad_index = bench(endpoint,"fixture","boolindex",1,1,2,8,None,return_token_ids=True)
        assert bad_index["completed_requests"] == 0 and bad_index["classifications"]["protocol_error"] == 1
        work = [dict(request_id=f"r{i}", prompt=p, arrival_seconds=0, tenant=f"tenant-{i % 2}")
                for i, p in enumerate(["hello", "reject429", "reject503", "cancel499"])]
        mixed = bench(endpoint, "fixture", "unused", 4, 2, 2, 8, None, workload=work)
        assert mixed["offered_requests"] == 4 and mixed["completed_requests"] == 1
        assert mixed["http_429_requests"] == mixed["http_503_requests"] == 1
        assert mixed["rejected_requests"] == 2 and mixed["cancelled_requests"] == 1
        assert mixed["http_accepted_requests"] == 1 and len(mixed["requests"]) == 4
        assert abs(mixed["reported_tokens_per_offered_second"] - 2 / mixed["offered_window_seconds"]) < .0001
        overloaded = bench(endpoint, "fixture", "unused", 4, 1, 2, 8, None,
            workload=[dict(request_id=f"r{i}", prompt="slow", arrival_seconds=0) for i in range(4)], max_pending=1)
        assert overloaded["offered_requests"] == 4 and overloaded["client_overload_requests"] == 3
        assert len(overloaded["requests"]) == 4 and overloaded["completed_requests"] == 1
        trace = dict(schema="zerogravity.serving.token-trace.v1", run_id=result["run_id"],
            clock="provider_monotonic_seconds", event_semantics="committed_output_token", requests=[])
        for row in result["requests"]:
            trace["requests"].append(dict(request_id=row["request_id"], wire_request_id=row["wire_request_id"],
                provider_response_id=row["provider_response_id"], complete=True,
                tokens=[dict(index=i, token_id=10 + i, committed=True, committed_at_seconds=float(i)) for i in range(2)]))
        assert validate_token_trace(trace, result["requests"], result["run_id"])["status"] == "provider_bound_complete"
        trace["requests"][0]["provider_response_id"] = "foreign-provider-request"
        assert validate_token_trace(trace, result["requests"], result["run_id"])["status"] == "incomplete"
        trace["requests"][0]["provider_response_id"] = result["requests"][0]["provider_response_id"]
        trace["requests"][0]["tokens"][1]["committed_at_seconds"] = -1
        assert validate_token_trace(trace, result["requests"], result["run_id"])["status"] == "invalid"
        trace["requests"][0]["tokens"][1]["committed_at_seconds"] = 1
        trace["requests"].pop()
        assert validate_token_trace(trace, result["requests"], result["run_id"])["status"] == "incomplete"
        one_trace = dict(schema="zerogravity.serving.token-trace.v1", run_id="fixture-trace",
            clock="provider_monotonic_seconds", event_semantics="committed_output_token",
            requests=[dict(request_id="request-0", wire_request_id="fixture-trace:request-0",
                provider_response_id="fixture-trace:request-0", complete=True,
                tokens=[dict(index=i, token_id=10 + i, committed=True, committed_at_seconds=float(i)) for i in range(2)])])
        traced = bench(endpoint, "fixture", "hello", 1, 1, 2, 8, None,
            run_id="fixture-trace", token_trace=one_trace,
            ttft_slo_seconds=8, chunk_slo_seconds=8, itl_slo_seconds=.25)
        assert traced["proxy_slo"]["requests_meeting_both"] == 1
        assert traced["provider_trace_slo"]["status"] == "provider_bound_complete"
        assert traced["provider_trace_slo"]["requests_meeting_both"] == 0
        assert traced["provider_trace_slo"]["provider_reported_committed_tokens_per_offered_second"] == 0
        assert traced["provider_trace_slo"]["qualified_source_correct_slo_goodput"] is None
        long_prompt = "x" * MAX_PROMPT_BYTES
        assert workload_records({"schema":WORKLOAD_SCHEMA,"requests":[
            dict(prompt=long_prompt,arrival_seconds=0)]},2)[0]["prompt"] == long_prompt
        assert len(workload_records({"requests":[dict(prompt="legacy",arrival_seconds=0)]},2)) == 1
        assert len(workload_records([dict(prompt="legacy-list",arrival_seconds=0)],2)) == 1
        population = [dict(request_id=f"population-{i}",prompt="x",arrival_seconds=0)
                      for i in range(1024)]
        assert len(workload_records(population,2)) == 1024
        full = [dict(request_id=f"large-{i}",prompt=long_prompt,arrival_seconds=0)
                for i in range(MAX_WORKLOAD_PROMPT_BYTES // MAX_PROMPT_BYTES)]
        assert len(workload_records({"schema":WORKLOAD_SCHEMA,"requests":full},2)) == MAX_WORKLOAD_PROMPT_BYTES // MAX_PROMPT_BYTES
        bounded = bench(endpoint,"fixture",long_prompt,1,1,2,8,None)
        assert bounded["completed_requests"] == 1, bounded
        long_output = bench(endpoint,"fixture","hello",1,1,MAX_OUTPUT_TOKENS,1200,None)
        assert long_output["completed_requests"] == 1
        try:
            bench(endpoint,"fixture","hello",1,1,MAX_OUTPUT_TOKENS,1200,None,return_token_ids=True)
            raise AssertionError("unqualified wire observation cap accepted")
        except ValueError:
            pass
        for bad in [[dict(request_id="same", prompt="a", arrival_seconds=0)] * 2,
                    [dict(prompt="a", arrival_seconds=float("nan"))],
                    [dict(prompt="a", arrival_seconds=True)],
                    [dict(prompt="a", arrival_seconds=0, unknown=True)],
                    [dict(prompt="x" * (MAX_PROMPT_BYTES + 1),arrival_seconds=0)],
                    full + [dict(request_id="too-large",prompt="x",arrival_seconds=0)],
                    population + [dict(request_id="population-1024",prompt="x",arrival_seconds=0)],
                    {"schema":"zerogravity.serving.workload.v2","requests":[]},
                    {"schema":WORKLOAD_SCHEMA,"requests":[],"extra":True}]:
            try:
                workload_records(bad, 2)
                raise AssertionError("invalid workload accepted")
            except ValueError:
                pass
        assert percentile([1., 2., 3., 4.], .95) == 4.
        print("SERVING_BENCH_SOURCE_FREE_SELF_TEST_PASS")
    finally:
        server.shutdown()
        server.server_close()
        task.join(timeout=3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--model")
    parser.add_argument("--prompt", default="Hi.")
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--api-key-env", default="ZEROGRAVITY_API_KEY")
    parser.add_argument("--workload", help="strict JSON requests: request_id,prompt,arrival_seconds,tenant,max_tokens")
    parser.add_argument("--closed-loop-workload", action="store_true",
                        help="dispatch distinct JSON prompts as bounded closed-loop requests; arrivals must be zero")
    parser.add_argument("--ttft-slo", type=float)
    parser.add_argument("--chunk-slo", type=float, help="SSE chunk proxy; never token ITL")
    parser.add_argument("--itl-slo", type=float, help="requires complete provider token trace")
    parser.add_argument("--token-events", help="provider token-trace.v1 JSON; read after requests complete")
    parser.add_argument("--return-token-ids", action="store_true", help="request actual token IDs; validate individual delivery and optional provider commit observations")
    parser.add_argument("--request-kind", choices=REQUEST_KINDS, default="chat",
                        help="OpenAI request route; responses is stateless text, completions preserves a pre-framed raw prompt")
    parser.add_argument("--provider-snapshot-url", help="raw before/after literal loopback HTTP JSON")
    parser.add_argument("--run-id", help="trace binding; default unique random run")
    parser.add_argument("--max-pending", type=int)
    parser.add_argument("--launch-deadline", type=float, help="open-loop client wait deadline before dispatch")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.model:
        parser.error("--model is required")
    import os
    try:
        work = load_workload(args.workload, args.max_tokens) if args.workload else None
        if work is not None:
            work = [{k: v for k, v in row.items() if k != "input_index"} for row in work]
        result = bench(args.endpoint, args.model, args.prompt, len(work) if work is not None else args.requests,
            args.concurrency, args.max_tokens, args.timeout, os.environ.get(args.api_key_env), workload=work,
            ttft_slo_seconds=args.ttft_slo, chunk_slo_seconds=args.chunk_slo, itl_slo_seconds=args.itl_slo,
            token_trace_path=args.token_events, snapshot_url=args.provider_snapshot_url, run_id=args.run_id,
            max_pending=args.max_pending, launch_deadline_seconds=args.launch_deadline,
            return_token_ids=args.return_token_ids, request_kind=args.request_kind,
            closed_loop_workload=args.closed_loop_workload)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Cannot benchmark: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
