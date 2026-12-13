"""Suite B agent loop, tool-calling chat client and ``run_item`` (gpumod-evnw).

``coding/llm_client.py`` is frozen and ``LLMClient.generate`` takes a single
user prompt, so suite B defines its own :class:`ToolChatClient` protocol
(``chat(messages, tools) -> ChatTurn``). :class:`LlamaServerToolClient` is the
live implementation over OpenAI ``tools`` on ``/v1/chat/completions``; fakes
implement the same protocol.

Failure split (E1 contract, ``hard/results.py``):

* model failure: tool-call or wall budget exhausted, a generation timeout,
  repeated malformed tool calls, or a turn the server rejects (HTTP 400/500,
  e.g. an unparseable tool call or an overflowing context). The final
  workspace is still scored and ``error`` is set.
* infrastructure failure: ``ConnectionError`` (unreachable server, other
  non-2xx statuses) or :class:`SandboxUnavailable`. Raised, so no record is
  written and the key shows as missing.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

import httpx

from gpumod.benchmarks.hard.results import HardItemResult
from gpumod.benchmarks.hard.suite_b.sandbox import (
    BwrapSandbox,
    SuiteBSandbox,
    collect_workspace,
    scorable_files,
)
from gpumod.benchmarks.hard.suite_b.task import SuiteBTask, task_sha256
from gpumod.benchmarks.hard.suite_b.tools import TOOL_NAMES, TOOL_SCHEMAS, ToolBox, Workspace
from gpumod.benchmarks.llama_server import usage_cached_tokens

SUITE_ID: Final = "B"
GRADER_VERSION: Final = "hidden-tests-v1"
MAX_TOOL_CALLS: Final = 20  # FINDINGS Q2: 10-20 tool calls per task
# Provisional per-item agent wall cap; size it from the pilot at the GO re-groom.
DEFAULT_WALL_S: Final = 600.0
MAX_MALFORMED: Final = 3  # consecutive malformed tool calls that end the loop

StopReason = str  # final | tool_budget | wall_budget | generation_timeout | turn_rejected | ...
MetaValue = str | int | float | bool | None

SYSTEM_PROMPT: Final = """\
You are a software engineer fixing an issue in a small Python repository.
The repository is the current directory (/work). You have four tools: bash, read, \
edit and write. Paths are relative to the repository root. There is no network \
access, and nothing can be installed; python and pytest are available.
Work in small steps: read the relevant code, change the files that need changing, \
and run commands to check your work. You may make at most {max_tool_calls} tool calls.
When the issue is resolved, reply with a short summary and no tool call."""


@dataclass(frozen=True)
class ToolCall:
    """One tool call requested by the model; ``arguments`` is the raw JSON text."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatTurn:
    """One assistant turn."""

    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning: str = ""
    timing: Mapping[str, Any] | None = None  # prompt/cached/generated tokens


class TurnRejected(Exception):  # noqa: N818 - a model-side outcome, not a program error
    """The server refused the turn (HTTP 400/500): a model failure, not infrastructure."""


@runtime_checkable
class ToolChatClient(Protocol):
    """A chat endpoint that supports OpenAI-style tool calls."""

    async def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> ChatTurn: ...


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _timing(data: Mapping[str, Any]) -> dict[str, Any] | None:
    timings = data.get("timings")
    if isinstance(timings, Mapping):
        return {
            "prompt_tokens": _int_or_none(timings.get("prompt_n")),
            "cached_tokens": _int_or_none(timings.get("cache_n")),
            "generated_tokens": _int_or_none(timings.get("predicted_n")),
        }
    usage = data.get("usage")
    if isinstance(usage, Mapping):
        cached = usage_cached_tokens(usage)
        prompt = _int_or_none(usage.get("prompt_tokens"))
        return {
            "prompt_tokens": None if prompt is None else max(0, prompt - (cached or 0)),
            "cached_tokens": cached,
            "generated_tokens": _int_or_none(usage.get("completion_tokens")),
        }
    return None


def _tool_calls(message: Mapping[str, Any]) -> tuple[ToolCall, ...]:
    calls: list[ToolCall] = []
    for n, raw in enumerate(message.get("tool_calls") or ()):
        if not isinstance(raw, Mapping):
            raw = {}
        fn = raw.get("function")
        if not isinstance(fn, Mapping):
            fn = {}
        args = fn.get("arguments", "")
        if not isinstance(args, str):
            args = json.dumps(args)
        call_id = str(raw.get("id") or f"call_{n}")
        calls.append(ToolCall(id=call_id, name=str(fn.get("name", "")), arguments=args))
    return tuple(calls)


class LlamaServerToolClient:
    """:class:`ToolChatClient` over llama-server (``--jinja``) or any OpenAI-compatible server."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = DEFAULT_WALL_S,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)

    async def close(self) -> None:
        await self._client.aclose()

    async def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> ChatTurn:
        body: dict[str, Any] = {
            "messages": [dict(m) for m in messages],
            "tools": [dict(t) for t in tools],
            **kwargs,
        }
        url = f"{self.base_url}/v1/chat/completions"
        try:
            response = await self._client.post(url, json=body)
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"request to {self.base_url} timed out") from exc
        except httpx.TransportError as exc:
            raise ConnectionError(f"cannot reach {self.base_url}: {exc}") from exc
        if response.status_code in (400, 500):
            raise TurnRejected(f"HTTP {response.status_code}: {response.text[:300]}")
        if response.status_code != 200:
            raise ConnectionError(f"HTTP {response.status_code} from {url}: {response.text[:300]}")
        data: dict[str, Any] = response.json()
        choices = data.get("choices") or [{}]
        message: Mapping[str, Any] = choices[0].get("message") or {}
        return ChatTurn(
            content=message.get("content") or "",
            tool_calls=_tool_calls(message),
            reasoning=message.get("reasoning_content") or "",
            timing=_timing(data),
        )


@dataclass
class AgentOutcome:
    """Scalars of one agent run."""

    stop_reason: StopReason = "final"
    error: str | None = None
    turns: int = 0
    tool_calls: int = 0
    malformed_calls: int = 0
    calls_by_tool: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TOOL_NAMES, 0))
    prompt_tokens: int = 0
    cached_tokens: int = 0
    generated_tokens: int = 0
    duration_s: float = 0.0

    def stop(self, reason: StopReason, error: str | None) -> AgentOutcome:
        self.stop_reason = reason
        self.error = error
        return self

    consecutive_malformed: int = 0

    def record_call(self, name: str, *, malformed: bool) -> None:
        self.tool_calls += 1
        if name in self.calls_by_tool:
            self.calls_by_tool[name] += 1
        if malformed:
            self.malformed_calls += 1
            self.consecutive_malformed += 1
        else:
            self.consecutive_malformed = 0

    def add_timing(self, timing: Mapping[str, Any] | None) -> None:
        if not timing:
            return
        self.prompt_tokens += _int_or_none(timing.get("prompt_tokens")) or 0
        self.cached_tokens += _int_or_none(timing.get("cached_tokens")) or 0
        self.generated_tokens += _int_or_none(timing.get("generated_tokens")) or 0


def initial_messages(task: SuiteBTask, *, max_tool_calls: int) -> list[dict[str, Any]]:
    """System prompt, then the issue with the repository file list."""
    listing = "\n".join(f"- {p}" for p in sorted(task.repo_files))
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_tool_calls=max_tool_calls)},
        {"role": "user", "content": f"Repository files:\n{listing}\n\nIssue:\n{task.issue}"},
    ]


def _assistant_message(turn: ChatTurn) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": turn.content}
    if turn.tool_calls:
        msg["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments},
            }
            for c in turn.tool_calls
        ]
    return msg


async def _execute_calls(
    turn: ChatTurn,
    toolbox: ToolBox,
    messages: list[dict[str, Any]],
    out: AgentOutcome,
    max_tool_calls: int,
) -> bool:
    """Run the turn's tool calls, appending results; True when a budget stopped the loop."""
    for call in turn.tool_calls:
        if out.tool_calls >= max_tool_calls:
            out.stop("tool_budget", f"tool budget exhausted ({max_tool_calls} calls)")
            return True
        result = await asyncio.to_thread(toolbox.dispatch, call.name, call.arguments)
        out.record_call(call.name, malformed=result.malformed)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result.text})
        if out.consecutive_malformed >= MAX_MALFORMED:
            out.stop("malformed_tool_calls", f"{MAX_MALFORMED} consecutive malformed tool calls")
            return True
    return False


async def run_agent(
    client: ToolChatClient,
    task: SuiteBTask,
    toolbox: ToolBox,
    *,
    max_tool_calls: int = MAX_TOOL_CALLS,
    wall_s: float = DEFAULT_WALL_S,
    sampler: Mapping[str, Any] | None = None,
) -> AgentOutcome:
    """Drive ``client`` through the tools until a final message or a budget.

    ``ConnectionError`` from the client propagates (infrastructure).
    """
    out = AgentOutcome()
    messages = initial_messages(task, max_tool_calls=max_tool_calls)
    kwargs = dict(sampler or {})
    start = time.monotonic()
    try:
        while True:
            remaining = wall_s - (time.monotonic() - start)
            if remaining <= 0:
                return out.stop("wall_budget", f"wall budget exhausted ({wall_s:g} s)")
            try:
                async with asyncio.timeout(remaining):
                    turn = await client.chat(messages, TOOL_SCHEMAS, **kwargs)
            except TimeoutError:
                return out.stop("generation_timeout", "generation timeout")
            except TurnRejected as exc:
                return out.stop("turn_rejected", f"turn rejected: {exc}")
            out.turns += 1
            out.add_timing(turn.timing)
            messages.append(_assistant_message(turn))
            if not turn.tool_calls:
                return out.stop("final", None)
            if await _execute_calls(turn, toolbox, messages, out, max_tool_calls):
                return out
    finally:
        out.duration_s = time.monotonic() - start


def _materialise(root: Path, files: Mapping[str, str]) -> None:
    for path, source in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")


def _changed_paths(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    return sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))


def _grade_error(sandbox_error: str | None) -> str | None:
    if sandbox_error is None:
        return None
    return (
        "solution run timeout" if sandbox_error == "run timeout" else f"sandbox: {sandbox_error}"
    )


async def run_item(
    client: ToolChatClient,
    task: SuiteBTask,
    *,
    sandbox: SuiteBSandbox | None = None,
    max_tool_calls: int = MAX_TOOL_CALLS,
    wall_s: float = DEFAULT_WALL_S,
    sampler: Mapping[str, Any] | None = None,
) -> HardItemResult:
    """Run the agent on ``task`` in a fresh workspace and score the final workspace.

    Raises:
        SandboxUnavailable: bwrap is missing or broken (no record).
        ConnectionError: the server is unreachable (no record).
    """
    box: SuiteBSandbox = sandbox if sandbox is not None else BwrapSandbox()
    start = time.perf_counter()
    root = Path(tempfile.mkdtemp(prefix="gpumod-suite-b-"))
    try:
        _materialise(root, task.repo_files)
        toolbox = ToolBox(Workspace(root), box)
        outcome = await run_agent(
            client, task, toolbox, max_tool_calls=max_tool_calls, wall_s=wall_s, sampler=sampler
        )
        final = await asyncio.to_thread(collect_workspace, root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    grade = await asyncio.to_thread(box.run_hidden, final, task.hidden_tests, task.test_names)
    changed = _changed_paths(scorable_files(task.repo_files), final)
    errors = [e for e in (outcome.error, _grade_error(grade.error)) if e is not None]
    meta: dict[str, MetaValue] = {
        "family": task.family_id,
        "variant": task.variant,
        "seed": task.seed,
        "suite_version": task.suite_version,
        "task_sha256": task_sha256(task),
        "grader_version": GRADER_VERSION,
        "stop_reason": outcome.stop_reason,
        "turns": outcome.turns,
        "tool_calls": outcome.tool_calls,
        **{f"calls_{name}": n for name, n in outcome.calls_by_tool.items()},
        "malformed_calls": outcome.malformed_calls,
        "files_changed": len(changed),
        "changed_paths": ",".join(changed),
        "prompt_tokens": outcome.prompt_tokens,
        "cached_tokens": outcome.cached_tokens,
        "generated_tokens": outcome.generated_tokens,
        "agent_s": round(outcome.duration_s, 3),
        "max_tool_calls": max_tool_calls,
        "wall_s": wall_s,
        "failed_tests": ",".join(grade.failed),
        "sandbox_error": grade.error,
    }
    passed = len(grade.passed)
    total = len(task.test_names)
    return HardItemResult(
        suite=SUITE_ID,
        key=(task.task_id,),
        score=passed / total,
        passed=passed,
        total=total,
        duration_s=time.perf_counter() - start,
        error="; ".join(errors) if errors else None,
        meta=meta,
    )
