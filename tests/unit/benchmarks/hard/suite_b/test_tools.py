"""Tool confinement and effects for suite B (gpumod-evnw, G3)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks.hard.suite_b.sandbox import ExecResult
from gpumod.benchmarks.hard.suite_b.tools import (
    TOOL_NAMES,
    TOOL_SCHEMAS,
    ToolBox,
    ToolError,
    Workspace,
)

if TYPE_CHECKING:
    from pathlib import Path


class _FakeBash:
    def __init__(self, result: ExecResult) -> None:
        self.result = result
        self.calls: list[tuple[Path, str, float]] = []

    def exec_bash(self, workspace: Path, command: str, *, timeout_s: float) -> ExecResult:
        self.calls.append((workspace, command, timeout_s))
        return self.result


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    root = tmp_path / "ws"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "test_vis.py").write_text("def test_v(): pass\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside", encoding="utf-8")
    (root / "escape").symlink_to(tmp_path)
    return Workspace(root)


def _box(ws: Workspace, result: ExecResult | None = None) -> ToolBox:
    return ToolBox(ws, _FakeBash(result or ExecResult(exit_code=0, output="", timed_out=False)))


@pytest.mark.parametrize(
    "path",
    ["/etc/passwd", "../secret.txt", "pkg/../../secret.txt", "escape/secret.txt", "conftest.py"],
    ids=["absolute", "dotdot", "nested-dotdot", "escaping-symlink", "conftest"],
)
def test_tools_refuse_paths_outside_workspace(ws: Workspace, path: str) -> None:
    box = _box(ws)
    with pytest.raises(ToolError):
        box.write(path, "pwned")
    with pytest.raises(ToolError):
        box.edit(path, "a", "b")
    assert not (ws.root / "conftest.py").exists()
    assert (ws.root.parent / "secret.txt").read_text(encoding="utf-8") == "outside"


@pytest.mark.parametrize("path", ["/etc/passwd", "../secret.txt", "escape/secret.txt"])
def test_read_refuses_paths_outside_workspace(ws: Workspace, path: str) -> None:
    with pytest.raises(ToolError):
        _box(ws).read(path)


@pytest.mark.parametrize("path", ["tests/test_new.py", "pkg/sitecustomize.py", "x.pth"])
def test_write_refuses_protected_names(ws: Workspace, path: str) -> None:
    with pytest.raises(ToolError, match="protected"):
        _box(ws).write(path, "x")


def test_read_allows_visible_test_files(ws: Workspace) -> None:
    assert "def test_v" in _box(ws).read("tests/test_vis.py")


def test_edit_requires_exactly_one_match(ws: Workspace) -> None:
    box = _box(ws)
    with pytest.raises(ToolError, match="2 times"):
        box.edit("pkg/a.py", "x = 1", "x = 3")
    with pytest.raises(ToolError, match="not found"):
        box.edit("pkg/a.py", "z = 9", "z = 3")
    box.edit("pkg/a.py", "y = 2", "y = 5")
    assert (ws.root / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 1\ny = 5\nx = 1\n"


def test_write_creates_parents_and_read_pages(ws: Workspace) -> None:
    box = _box(ws)
    box.write("pkg/sub/new.py", "".join(f"line{i}\n" for i in range(1, 11)))
    assert (ws.root / "pkg" / "sub" / "new.py").is_file()
    page = box.read("pkg/sub/new.py", offset=3, limit=2)
    assert page.startswith("line3\nline4\n")
    assert "offset=5" in page


def test_read_missing_file_is_tool_error(ws: Workspace) -> None:
    with pytest.raises(ToolError, match="no such file"):
        _box(ws).read("pkg/missing.py")


def test_bash_output_truncated_and_timeout_returned_to_model(ws: Workspace) -> None:
    big = _box(ws, ExecResult(exit_code=1, output="A" * 5000 + "B" * 5000, timed_out=False))
    out = big.bash("make noise")
    assert "truncated" in out
    assert out.rstrip().endswith("[exit code: 1]")
    slow = _box(ws, ExecResult(exit_code=None, output="partial", timed_out=True))
    out = slow.bash("sleep 99")
    assert "partial" in out
    assert "timed out after 30" in out


def test_bash_uses_30s_timeout_and_workspace_root(ws: Workspace) -> None:
    fake = _FakeBash(ExecResult(exit_code=0, output="ok", timed_out=False))
    ToolBox(ws, fake).bash("ls")
    assert fake.calls == [(ws.root, "ls", 30.0)]


def test_dispatch_returns_errors_to_model_and_flags_malformed(ws: Workspace) -> None:
    box = _box(ws)
    ok = box.dispatch("read", json.dumps({"path": "pkg/a.py"}))
    assert not ok.is_error
    assert not ok.malformed
    refused = box.dispatch("write", json.dumps({"path": "/etc/x", "content": "x"}))
    assert refused.is_error
    assert not refused.malformed
    assert "error" in refused.text.lower()
    for name, args in (("read", "{not json"), ("nope", "{}"), ("edit", json.dumps({"path": 1}))):
        bad = box.dispatch(name, args)
        assert bad.is_error
        assert bad.malformed


def test_tool_schemas_cover_the_four_tools() -> None:
    names = [s["function"]["name"] for s in TOOL_SCHEMAS]
    assert names == list(TOOL_NAMES) == ["bash", "read", "edit", "write"]
