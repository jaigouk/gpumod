"""Tests for the multi-client concurrency check (gpumod-cfxs.1).

No network: ``run_check`` and ``model_status`` take an injected
``httpx.MockTransport``.
"""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from gpumod.services.concurrency_check import (
    CheckPlan,
    RequestResult,
    evaluate,
    expected_slots_from_args,
    model_status,
    model_statuses,
    run_check,
)

_MODEL = "code-a"


def _plan(**kw: object) -> CheckPlan:
    base: dict[str, object] = {
        "base_url": "http://127.0.0.1:7140",
        "model": _MODEL,
        "clients": 4,
        "max_tokens": 16,
        "concurrency_limit": 32,
    }
    base.update(kw)
    return CheckPlan.model_validate(base)


def _ok(i: int, tokens: int = 16) -> RequestResult:
    return RequestResult(
        index=i, stream=i % 2 == 0, status=200, ttft_s=0.1, total_s=1.0, completion_tokens=tokens
    )


def _status(i: int, code: int) -> RequestResult:
    return RequestResult(index=i, stream=False, status=code, total_s=0.01)


# ---------------------------------------------------------------------------
# expected_slots_from_args
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "slots"),
    [
        ("", 1),
        ("--parallel 2 -kvu --spec-type draft-mtp", 2),
        ("-np 4", 4),
        ("--parallel=3", 3),
        ("--threads 16", 1),
        ("--parallel notanumber", 1),
    ],
)
def test_expected_slots_from_args(args: str, slots: int) -> None:
    assert expected_slots_from_args(args) == slots


# ---------------------------------------------------------------------------
# CheckPlan validation
# ---------------------------------------------------------------------------


def test_plan_caps_clients_and_max_tokens() -> None:
    with pytest.raises(ValidationError, match="clients"):
        _plan(clients=129)
    with pytest.raises(ValidationError, match="clients"):
        _plan(clients=0)
    with pytest.raises(ValidationError, match="max_tokens"):
        _plan(max_tokens=513)


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


def test_all_200_under_limit_passes() -> None:
    report = evaluate(_plan(), [_ok(i) for i in range(4)], wall_s=2.0, max_busy_slots=None)
    assert report.verdict == "PASS"
    assert report.reasons == []
    assert report.summary_line().startswith("PASS")


def test_a_500_under_limit_fails() -> None:
    results = [_ok(0), _ok(1), _ok(2), _status(3, 500)]
    report = evaluate(_plan(), results, wall_s=2.0, max_busy_slots=None)
    assert report.verdict == "FAIL"
    assert any("500" in r for r in report.reasons)


def test_transport_error_under_limit_fails() -> None:
    err = RequestResult(index=3, stream=False, status=None, error="ConnectError", total_s=0.0)
    report = evaluate(_plan(), [_ok(0), _ok(1), _ok(2), err], wall_s=1.0, max_busy_slots=None)
    assert report.verdict == "FAIL"


def test_a_200_with_no_tokens_fails() -> None:
    results = [_ok(0), _ok(1), _ok(2), _ok(3, tokens=0)]
    report = evaluate(_plan(), results, wall_s=2.0, max_busy_slots=None)
    assert report.verdict == "FAIL"
    assert any("no tokens" in r for r in report.reasons)


def test_over_limit_with_429_passes() -> None:
    plan = _plan(clients=40)
    results = [_ok(i) for i in range(32)] + [_status(i, 429) for i in range(32, 40)]
    report = evaluate(plan, results, wall_s=10.0, max_busy_slots=None)
    assert report.verdict == "PASS", report.reasons


def test_over_limit_without_429_fails() -> None:
    plan = _plan(clients=40)
    report = evaluate(plan, [_ok(i) for i in range(40)], wall_s=10.0, max_busy_slots=None)
    assert report.verdict == "FAIL"
    assert any("429" in r for r in report.reasons)


def test_over_limit_with_other_error_fails() -> None:
    plan = _plan(clients=40)
    results = [_ok(i) for i in range(32)] + [_status(i, 429) for i in range(32, 39)]
    results.append(_status(39, 502))
    report = evaluate(plan, results, wall_s=10.0, max_busy_slots=None)
    assert report.verdict == "FAIL"


def test_over_limit_with_too_few_200_fails() -> None:
    plan = _plan(clients=40)
    results = [_ok(i) for i in range(20)] + [_status(i, 429) for i in range(20, 40)]
    report = evaluate(plan, results, wall_s=10.0, max_busy_slots=None)
    assert report.verdict == "FAIL"


def test_slots_not_parallel_fails() -> None:
    plan = _plan(expected_slots=2, slots_url="http://127.0.0.1:7145/slots")
    report = evaluate(plan, [_ok(i) for i in range(4)], wall_s=2.0, max_busy_slots=1)
    assert report.verdict == "FAIL"
    assert any("parallel" in r for r in report.reasons)


def test_slots_parallel_passes() -> None:
    plan = _plan(expected_slots=2, slots_url="http://127.0.0.1:7145/slots")
    report = evaluate(plan, [_ok(i) for i in range(4)], wall_s=2.0, max_busy_slots=2)
    assert report.verdict == "PASS"


def test_slots_unreadable_is_a_note_not_a_failure() -> None:
    plan = _plan(expected_slots=2, slots_url="http://127.0.0.1:7145/slots")
    report = evaluate(plan, [_ok(i) for i in range(4)], wall_s=2.0, max_busy_slots=None)
    assert report.verdict == "PASS"
    assert any("/slots" in n for n in report.notes)


@pytest.mark.parametrize(("clients", "verdict"), [(32, "PASS"), (33, "FAIL")])
def test_limit_boundary(clients: int, verdict: str) -> None:
    plan = _plan(clients=clients)
    report = evaluate(plan, [_ok(i) for i in range(clients)], wall_s=5.0, max_busy_slots=None)
    assert report.verdict == verdict, report.reasons


def test_a_429_under_the_limit_fails() -> None:
    results = [_ok(0), _ok(1), _ok(2), _status(3, 429)]
    report = evaluate(_plan(), results, wall_s=1.0, max_busy_slots=None)
    assert report.verdict == "FAIL"
    assert any("429" in r for r in report.reasons)


def test_single_slot_member_is_not_judged_on_slots() -> None:
    # A 1-slot member finishing between /slots polls must not FAIL (review m2).
    plan = _plan(clients=1, expected_slots=1, slots_url="http://127.0.0.1:7121/slots")
    report = evaluate(plan, [_ok(0)], wall_s=0.2, max_busy_slots=0)
    assert report.verdict == "PASS", report.reasons


def test_one_client_does_not_need_two_slots() -> None:
    plan = _plan(clients=1, expected_slots=2, slots_url="http://127.0.0.1:7145/slots")
    report = evaluate(plan, [_ok(0)], wall_s=1.0, max_busy_slots=1)
    assert report.verdict == "PASS"


# ---------------------------------------------------------------------------
# run_check / model_status against a fake server
# ---------------------------------------------------------------------------


def _sse(tokens: int) -> bytes:
    chunks = [
        {"choices": [{"delta": {"content": "x"}}]},
        {"choices": [], "usage": {"completion_tokens": tokens}},
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return body.encode()


def _fake_server(*, chat_status: int = 200, busy: int = 2) -> tuple[httpx.MockTransport, dict]:
    seen: dict[str, list] = {"chat": [], "slots": []}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots":
            seen["slots"].append(1)
            slots = [{"id": i, "is_processing": i < busy} for i in range(2)]
            return httpx.Response(200, json=slots)
        if request.url.path == "/v1/models":
            data = [
                {"id": _MODEL, "status": {"value": "loaded"}},
                {"id": "pi-b", "status": {"value": "unloaded"}},
            ]
            return httpx.Response(200, json={"data": data})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content)
            seen["chat"].append(body)
            if chat_status != 200:
                return httpx.Response(chat_status, json={"error": "nope"})
            if body.get("stream"):
                return httpx.Response(
                    200,
                    content=_sse(body["max_tokens"]),
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "x"}}],
                    "usage": {"completion_tokens": body["max_tokens"]},
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler), seen


async def test_run_check_mixes_stream_and_plain_and_passes() -> None:
    transport, seen = _fake_server()
    plan = _plan(clients=4, expected_slots=2, slots_url="http://127.0.0.1:7145/slots")
    report = await run_check(plan, transport=transport)
    assert report.verdict == "PASS", report.reasons
    assert len(seen["chat"]) == 4
    assert sorted(bool(b.get("stream")) for b in seen["chat"]) == [False, False, True, True]
    assert all(b["model"] == _MODEL and b["max_tokens"] == 16 for b in seen["chat"])
    assert all(r.completion_tokens == 16 for r in report.results)
    assert all(r.ttft_s is not None for r in report.results if r.stream)
    assert report.max_busy_slots == 2


async def test_run_check_reports_server_errors() -> None:
    transport, _ = _fake_server(chat_status=503)
    report = await run_check(_plan(clients=2), transport=transport)
    assert report.verdict == "FAIL"
    assert {r.status for r in report.results} == {503}


def _custom_server(chat: httpx.Response) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return chat
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def test_stream_without_usage_chunk_fails() -> None:
    body = b'data: {"choices": [{"delta": {"content": "x"}}]}\n\ndata: [DONE]\n\n'
    transport = _custom_server(httpx.Response(200, content=body))
    report = await run_check(_plan(clients=1), transport=transport)
    assert report.verdict == "FAIL"
    assert report.results[0].completion_tokens is None


async def test_non_object_payload_is_recorded_not_raised() -> None:
    # A list body / list SSE chunk must become one bad result, not abort the run (review m5).
    transport = _custom_server(httpx.Response(200, content=b"data: [1, 2]\n\n", json=None))
    report = await run_check(_plan(clients=2), transport=transport)
    assert len(report.results) == 2
    assert report.verdict == "FAIL"


async def test_idle_or_broken_slots_endpoint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots":
            return httpx.Response(500)
        body = json.loads(request.content)
        if body.get("stream"):
            return httpx.Response(200, content=_sse(4))
        return httpx.Response(200, json={"usage": {"completion_tokens": 4}})

    plan = _plan(clients=2, expected_slots=2, slots_url="http://127.0.0.1:7145/slots")
    report = await run_check(plan, transport=httpx.MockTransport(handler))
    assert report.max_busy_slots is None
    assert report.verdict == "PASS"
    assert any("/slots" in n for n in report.notes)


async def test_model_statuses_maps_every_entry() -> None:
    # gpumod-c5k1: every /v1/models entry is mapped, so a member with no status
    # (unknown state) is visible to the refusal guard instead of looking absent.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            data = [
                {"id": "code-a", "status": {"value": "loaded"}},
                {"id": "pi-b", "status": {"value": "unloaded"}},
                {"id": "no-status"},
            ]
            return httpx.Response(200, json={"data": data})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        statuses = await model_statuses(client, "http://127.0.0.1:7140")
    assert statuses == {
        "code-a": "loaded",
        "pi-b": "unloaded",
        "no-status": "",
    }


async def test_model_status_reads_llama_swap_status() -> None:
    transport, _ = _fake_server()
    async with httpx.AsyncClient(transport=transport) as client:
        assert await model_status(client, "http://127.0.0.1:7140", _MODEL) == "loaded"
        assert await model_status(client, "http://127.0.0.1:7140", "pi-b") == "unloaded"
        assert await model_status(client, "http://127.0.0.1:7140", "missing") is None
