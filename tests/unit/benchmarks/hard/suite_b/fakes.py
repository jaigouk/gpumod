"""Scripted ToolChatClient fakes and a tiny in-test task (gpumod-evnw tests only)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from gpumod.benchmarks.hard.suite_b.agent import ChatTurn, ToolCall
from gpumod.benchmarks.hard.suite_b.task import SuiteBTask, declared_test_names

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

BROKEN = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"

_TESTS = """from calc.ops import add


def test_small():
    assert add(1, 2) == 3


def test_zero():
    assert add(0, 5) == 5


def test_negative():
    assert add(-1, -2) == -3


def test_mixed():
    assert add(-4, 9) == 5


def test_large():
    assert add(10**6, 1) == 10**6 + 1


def test_symmetric():
    assert add(3, 7) == add(7, 3) == 10
"""


def tiny_task() -> SuiteBTask:
    return SuiteBTask(
        family_id="B9",
        variant=0,
        seed=0,
        suite_version=1,
        task_id="B9-v000",
        repo_files={"calc/__init__.py": "", "calc/ops.py": BROKEN},
        issue="`calc.ops.add(a, b)` must return the sum. Example: add(1, 2) == 3.",
        hidden_tests=_TESTS,
        test_names=declared_test_names(_TESTS),
        allowed_paths=("calc/ops.py",),
        params={},
    )


def call(name: str, args: Mapping[str, Any] | str, call_id: str = "c1") -> ToolCall:
    raw = args if isinstance(args, str) else json.dumps(args)
    return ToolCall(id=call_id, name=name, arguments=raw)


def turn(*calls: ToolCall, content: str = "") -> ChatTurn:
    return ChatTurn(
        content=content,
        tool_calls=tuple(calls),
        timing={"prompt_tokens": 100, "cached_tokens": 40, "generated_tokens": 20},
    )


FINAL = turn(content="Done.")


@dataclass
class ScriptedClient:
    """Replays ``turns``; after the script, repeats ``then`` (or a final message)."""

    turns: Sequence[ChatTurn | BaseException]
    then: Callable[[int], ChatTurn] | None = None
    delay_s: float = 0.0
    seen: list[list[dict[str, Any]]] = field(default_factory=list)
    tool_names: list[str] = field(default_factory=list)

    async def chat(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], **_: Any
    ) -> ChatTurn:
        self.seen.append([dict(m) for m in messages])
        self.tool_names = [t["function"]["name"] for t in tools]
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        n = len(self.seen) - 1
        if n < len(self.turns):
            step = self.turns[n]
            if isinstance(step, BaseException):
                raise step
            return step
        return self.then(n) if self.then is not None else FINAL
