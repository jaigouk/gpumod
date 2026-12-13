"""Agent loop, failure split and HardItemResult contract for suite B (gpumod-evnw, G1/G4)."""

from __future__ import annotations

import inspect
import typing
from pathlib import Path

import pytest

from gpumod.benchmarks.hard.results import HardItemResult
from gpumod.benchmarks.hard.suite_b import agent
from gpumod.benchmarks.hard.suite_b import sandbox as sb
from gpumod.benchmarks.hard.suite_b.agent import TurnRejected, run_agent, run_item
from gpumod.benchmarks.hard.suite_b.sandbox import BwrapSandbox, SandboxUnavailable
from gpumod.benchmarks.hard.suite_b.tools import ToolBox, Workspace
from tests.unit.benchmarks.hard.suite_b.fakes import (
    FINAL,
    FIXED,
    ScriptedClient,
    call,
    tiny_task,
    turn,
)


@pytest.fixture(scope="module")
def sandbox() -> BwrapSandbox:
    return BwrapSandbox()


def _toolbox(tmp_path: Path, sandbox: BwrapSandbox) -> ToolBox:
    root = tmp_path / "ws"
    root.mkdir()
    for path, source in tiny_task().repo_files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(source, encoding="utf-8")
    return ToolBox(Workspace(root), sandbox)


def _read_forever(n: int) -> typing.Any:
    return turn(call("read", {"path": "calc/ops.py"}, f"r{n}"))


async def test_agent_loop_stops_on_final_message_and_on_budget(
    tmp_path: Path, sandbox: BwrapSandbox
) -> None:
    final = await run_agent(ScriptedClient([FINAL]), tiny_task(), _toolbox(tmp_path, sandbox))
    assert final.stop_reason == "final"
    assert final.error is None
    assert final.tool_calls == 0
    assert final.turns == 1

    (tmp_path / "b").mkdir()
    client = ScriptedClient([], then=_read_forever)
    budget = await run_agent(
        client, tiny_task(), _toolbox(tmp_path / "b", sandbox), max_tool_calls=3
    )
    assert budget.stop_reason == "tool_budget"
    assert budget.error is not None
    assert budget.tool_calls == 3
    assert budget.calls_by_tool["read"] == 3


async def test_loop_appends_tool_results_and_sends_schemas(
    tmp_path: Path, sandbox: BwrapSandbox
) -> None:
    client = ScriptedClient([turn(call("read", {"path": "calc/ops.py"}, "id-1")), FINAL])
    out = await run_agent(client, tiny_task(), _toolbox(tmp_path, sandbox))
    assert out.stop_reason == "final"
    assert client.tool_names == ["bash", "read", "edit", "write"]
    first, second = client.seen
    assert first[0]["role"] == "system"
    assert first[1]["role"] == "user"
    assert tiny_task().issue in first[1]["content"]
    assert second[-2]["role"] == "assistant"
    assert second[-2]["tool_calls"][0]["id"] == "id-1"
    assert second[-1] == {
        "role": "tool",
        "tool_call_id": "id-1",
        "content": "def add(a, b):\n    return a - b\n",
    }


async def test_wall_budget_and_generation_timeout_are_model_failures(
    tmp_path: Path, sandbox: BwrapSandbox
) -> None:
    slow = ScriptedClient([], then=_read_forever, delay_s=0.5)
    out = await run_agent(slow, tiny_task(), _toolbox(tmp_path, sandbox), wall_s=0.2)
    assert out.stop_reason == "generation_timeout"
    assert out.error is not None

    (tmp_path / "t").mkdir()
    timing_out = ScriptedClient([TimeoutError("read timed out")])
    out = await run_agent(timing_out, tiny_task(), _toolbox(tmp_path / "t", sandbox))
    assert out.stop_reason == "generation_timeout"


async def test_rejected_turn_is_a_model_failure(tmp_path: Path, sandbox: BwrapSandbox) -> None:
    client = ScriptedClient([TurnRejected("HTTP 500: failed to parse tool call")])
    out = await run_agent(client, tiny_task(), _toolbox(tmp_path, sandbox))
    assert out.stop_reason == "turn_rejected"
    assert out.error is not None
    assert "500" in out.error


async def test_malformed_tool_calls_stop_the_loop(tmp_path: Path, sandbox: BwrapSandbox) -> None:
    bad = ScriptedClient([], then=lambda n: turn(call("read", "{oops", f"m{n}")))
    out = await run_agent(bad, tiny_task(), _toolbox(tmp_path, sandbox))
    assert out.stop_reason == "malformed_tool_calls"
    assert out.malformed_calls == agent.MAX_MALFORMED
    assert out.error is not None


async def test_model_failure_still_scores_final_workspace_with_error_set(
    sandbox: BwrapSandbox,
) -> None:
    fix = turn(call("write", {"path": "calc/ops.py", "content": FIXED}, "w1"))
    client = ScriptedClient([fix], then=_read_forever)
    result = await run_item(client, tiny_task(), sandbox=sandbox, max_tool_calls=4)
    assert result.score == 1.0
    assert result.error is not None
    assert "budget" in result.error
    assert result.meta["stop_reason"] == "tool_budget"


async def test_connection_error_writes_no_record(sandbox: BwrapSandbox) -> None:
    client = ScriptedClient([ConnectionError("refused")])
    with pytest.raises(ConnectionError):
        await run_item(client, tiny_task(), sandbox=sandbox)


async def test_missing_bwrap_writes_no_record(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sb.shutil, "which", lambda _name: None)
    with pytest.raises(SandboxUnavailable):
        await run_item(ScriptedClient([FINAL]), tiny_task())


async def test_run_item_returns_hard_item_result_keyed_by_task_id(
    sandbox: BwrapSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[Path] = []
    real = agent.tempfile.mkdtemp

    def spy(*args: typing.Any, **kwargs: typing.Any) -> str:
        path = real(*args, **kwargs)
        made.append(Path(path))
        return path

    monkeypatch.setattr(agent.tempfile, "mkdtemp", spy)
    script = [
        turn(call("bash", {"command": "ls calc"}, "b1")),
        turn(call("edit", {"path": "calc/ops.py", "old": "a - b", "new": "a + b"}, "e1")),
        FINAL,
    ]
    result = await run_item(ScriptedClient(script), tiny_task(), sandbox=sandbox)
    assert isinstance(result, HardItemResult)
    assert result.suite == "B"
    assert result.key == ("B9-v000",)
    assert (result.passed, result.total, result.score) == (6, 6, 1.0)
    assert result.error is None
    meta = result.meta
    assert meta["stop_reason"] == "final"
    assert (meta["tool_calls"], meta["calls_bash"], meta["calls_edit"]) == (2, 1, 1)
    assert meta["turns"] == 3
    assert meta["files_changed"] == 1
    assert meta["changed_paths"] == "calc/ops.py"
    assert meta["prompt_tokens"] == 300
    assert meta["cached_tokens"] == 120
    assert all(not isinstance(v, (dict, list, tuple)) for v in meta.values())
    assert made
    assert not any(p.exists() for p in made)


async def test_noop_scores_zero_without_error(sandbox: BwrapSandbox) -> None:
    result = await run_item(ScriptedClient([FINAL]), tiny_task(), sandbox=sandbox)
    assert (result.score, result.error) == (0.0, None)
    assert result.meta["failed_tests"]


def test_run_item_signature_matches_gate_g4() -> None:
    assert inspect.iscoroutinefunction(run_item)
    assert list(inspect.signature(run_item).parameters)[:2] == ["client", "task"]
    assert typing.get_type_hints(run_item)["return"] is HardItemResult
