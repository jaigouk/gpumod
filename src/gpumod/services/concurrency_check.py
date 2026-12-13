"""Multi-client concurrency check for an OpenAI-compatible endpoint (gpumod-cfxs.1).

Fires ``clients`` chat completions at once, as several independent clients
would, and judges the result. Built for llama-swap on the LAN port (gpumod-no7z),
whose v282 ``concurrencyLimit`` answers request limit+1 with an immediate 429,
in front of a llama.cpp member that may run several slots (``--parallel N``).
While the requests run, the member's ``/slots`` is polled to see how many slots
decode at once.

Rules (``evaluate``):

1. ``clients <= concurrency_limit``: every request is 200 and produced tokens.
2. ``clients > concurrency_limit``: only 200 and 429, at least one 429, and at
   least ``concurrency_limit`` 200s.
3. With ``expected_slots >= 2`` and ``clients >= expected_slots``: the most
   slots seen processing at once is at least ``expected_slots``. An unreadable
   ``/slots`` is a note, not a failure.

No CLI or settings here; the HTTP transport is injectable for tests.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

MAX_CLIENTS = 128
MAX_TOKENS_CAP = 512
SLOT_POLL_INTERVAL_S = 0.25

_PARALLEL_RE = re.compile(r"(?:^|\s)(?:--parallel|-np)(?:=|\s+)(\S+)")


class RequestResult(BaseModel):
    """What one simulated client saw."""

    model_config = ConfigDict(extra="forbid")

    index: int
    stream: bool
    status: int | None
    error: str | None = None
    ttft_s: float | None = None
    total_s: float
    completion_tokens: int | None = None


class CheckPlan(BaseModel):
    """What to send, where, and what the endpoint is expected to do."""

    model_config = ConfigDict(extra="forbid")

    base_url: str
    model: str
    clients: int = Field(ge=1, le=MAX_CLIENTS)
    max_tokens: int = Field(ge=1, le=MAX_TOKENS_CAP)
    concurrency_limit: int = Field(ge=1)
    expected_slots: int | None = Field(default=None, ge=1)
    slots_url: str | None = None
    timeout_s: float = Field(default=300.0, gt=0)


class CheckReport(BaseModel):
    """The verdict plus the raw per-request results."""

    model_config = ConfigDict(extra="forbid")

    plan: CheckPlan
    results: list[RequestResult]
    wall_s: float
    max_busy_slots: int | None
    verdict: Literal["PASS", "FAIL"]
    reasons: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.results:
            key = str(r.status) if r.status is not None else f"error:{r.error}"
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def total_tokens(self) -> int:
        return sum(r.completion_tokens or 0 for r in self.results if r.status == 200)

    def summary_line(self) -> str:
        counts = " ".join(f"{k}x{v}" for k, v in self.status_counts().items())
        rate = self.total_tokens() / self.wall_s if self.wall_s > 0 else 0.0
        busy = "?" if self.max_busy_slots is None else str(self.max_busy_slots)
        line = (
            f"{self.verdict} clients={self.plan.clients} model={self.plan.model} "
            f"statuses=[{counts}] wall={self.wall_s:.1f}s aggregate={rate:.1f} tok/s "
            f"max_busy_slots={busy}"
        )
        if self.reasons:
            line += " reasons: " + "; ".join(self.reasons)
        return line


def expected_slots_from_args(extra_args: str) -> int:
    """Slot count from llama-server args (``--parallel N`` / ``-np N``), default 1."""
    match = _PARALLEL_RE.search(extra_args)
    if match is None:
        return 1
    try:
        return max(1, int(match.group(1)))
    except ValueError:
        return 1


def _kinds(results: list[RequestResult]) -> str:
    return ", ".join(
        sorted({str(r.status) if r.status is not None else str(r.error) for r in results})
    )


def _status_reasons(plan: CheckPlan, results: list[RequestResult]) -> list[str]:
    """Rules 1 and 2: statuses and tokens."""
    reasons: list[str] = []
    ok = [r for r in results if r.status == 200]
    empty = [r.index for r in ok if not r.completion_tokens]
    if empty:
        reasons.append(f"{len(empty)} x 200 with no tokens (requests {empty[:5]})")
    bad = [r for r in results if r.status != 200]
    if plan.clients <= plan.concurrency_limit:
        if bad:
            reasons.append(f"{len(bad)} of {plan.clients} requests not 200: {_kinds(bad)}")
        return reasons
    other = [r for r in bad if r.status != 429]
    if other:
        reasons.append(f"{len(other)} requests neither 200 nor 429: {_kinds(other)}")
    if len(other) == len(bad):
        reasons.append(
            f"no 429 with {plan.clients} clients over concurrency limit {plan.concurrency_limit}"
        )
    if len(ok) < plan.concurrency_limit:
        reasons.append(
            f"only {len(ok)} x 200, expected at least the limit {plan.concurrency_limit}"
        )
    return reasons


def _slot_findings(plan: CheckPlan, max_busy_slots: int | None) -> tuple[list[str], list[str]]:
    """Rule 3: ``(reasons, notes)`` for slot parallelism."""
    # A 1-slot member has nothing to prove in parallel, and a short run can finish
    # between two polls (review m2): judge slots only for --parallel 2 and up.
    if plan.expected_slots is None or plan.expected_slots < 2:
        return [], []
    if plan.clients < plan.expected_slots:
        return [], []
    if max_busy_slots is None:
        if plan.slots_url is None:
            return [], []
        return [], [f"/slots at {plan.slots_url} was never readable"]
    if max_busy_slots < plan.expected_slots:
        return [
            f"slots did not run in parallel: at most {max_busy_slots} busy, "
            f"expected {plan.expected_slots}"
        ], []
    return [], []


def evaluate(
    plan: CheckPlan,
    results: list[RequestResult],
    *,
    wall_s: float,
    max_busy_slots: int | None,
) -> CheckReport:
    """Apply rules 1-3 (module docstring) and build the report."""
    slot_reasons, notes = _slot_findings(plan, max_busy_slots)
    reasons = _status_reasons(plan, results) + slot_reasons
    return CheckReport(
        plan=plan,
        results=sorted(results, key=lambda r: r.index),
        wall_s=wall_s,
        max_busy_slots=max_busy_slots,
        verdict="FAIL" if reasons else "PASS",
        reasons=reasons,
        notes=notes,
    )


async def model_statuses(client: httpx.AsyncClient, base_url: str) -> dict[str, str]:
    """llama-swap's ``status.value`` for every ``/v1/models`` entry.

    An entry with no status value maps to ``"" (unknown state: callers must
    treat it as not ``unloaded``). Raises ``httpx.HTTPError`` when the endpoint
    cannot be read.
    """
    resp = await client.get(f"{base_url.rstrip('/')}/v1/models")
    resp.raise_for_status()
    statuses: dict[str, str] = {}
    for entry in resp.json().get("data", []):
        model_id = entry.get("id")
        if model_id is None:
            continue
        status = entry.get("status")
        value = status.get("value") if isinstance(status, dict) else None
        statuses[str(model_id)] = str(value) if value is not None else ""
    return statuses


async def model_status(client: httpx.AsyncClient, base_url: str, model: str) -> str | None:
    """llama-swap's ``status.value`` for ``model`` from ``/v1/models``; None if absent.

    Raises ``httpx.HTTPError`` when the endpoint cannot be read.
    """
    value = (await model_statuses(client, base_url)).get(model)
    return value or None


def _prompt(index: int) -> str:
    return f"Client {index}: write a Python one-liner that reverses a string."


async def _one_request(client: httpx.AsyncClient, plan: CheckPlan, index: int) -> RequestResult:
    stream = index % 2 == 0
    body: dict[str, object] = {
        "model": plan.model,
        "max_tokens": plan.max_tokens,
        "stream": stream,
        "messages": [{"role": "user", "content": _prompt(index)}],
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    url = f"{plan.base_url.rstrip('/')}/v1/chat/completions"
    t0 = time.perf_counter()
    ttft: float | None = None
    tokens: int | None = None
    try:
        if stream:
            async with client.stream("POST", url, json=body) as resp:
                status = resp.status_code
                if status == 200:
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        usage = json.loads(line[6:]).get("usage")
                        if usage:
                            tokens = usage.get("completion_tokens")
                else:
                    await resp.aread()
        else:
            resp = await client.post(url, json=body)
            status = resp.status_code
            if status == 200:
                tokens = (resp.json().get("usage") or {}).get("completion_tokens")
    except (httpx.HTTPError, json.JSONDecodeError, AttributeError, TypeError) as exc:
        # A non-object payload becomes one bad result, not an aborted run.
        return RequestResult(
            index=index,
            stream=stream,
            status=None,
            error=type(exc).__name__,
            total_s=time.perf_counter() - t0,
        )
    return RequestResult(
        index=index,
        stream=stream,
        status=status,
        ttft_s=ttft,
        total_s=time.perf_counter() - t0,
        completion_tokens=tokens,
    )


async def _poll_busy_slots(
    client: httpx.AsyncClient, url: str, stop: asyncio.Event, seen: list[int]
) -> None:
    while not stop.is_set():
        try:
            resp = await client.get(url, timeout=5.0)
            if resp.status_code == 200:
                seen.append(sum(1 for s in resp.json() if s.get("is_processing")))
        except (httpx.HTTPError, json.JSONDecodeError, AttributeError, TypeError):
            pass
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=SLOT_POLL_INTERVAL_S)


async def run_check(
    plan: CheckPlan, *, transport: httpx.AsyncBaseTransport | None = None
) -> CheckReport:
    """Send ``plan.clients`` requests at once, watch ``/slots``, and evaluate."""
    limits = httpx.Limits(max_connections=plan.clients + 2, max_keepalive_connections=0)
    async with httpx.AsyncClient(
        transport=transport, timeout=plan.timeout_s, limits=limits
    ) as client:
        stop = asyncio.Event()
        busy: list[int] = []
        poller = (
            asyncio.create_task(_poll_busy_slots(client, plan.slots_url, stop, busy))
            if plan.slots_url
            else None
        )
        t0 = time.perf_counter()
        try:
            results = list(
                await asyncio.gather(*(_one_request(client, plan, i) for i in range(plan.clients)))
            )
        finally:
            wall = time.perf_counter() - t0
            stop.set()
            if poller is not None:
                await poller
    return evaluate(plan, results, wall_s=wall, max_busy_slots=max(busy) if busy else None)
