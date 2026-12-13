"""Real-bwrap sandbox tests for suite B (gpumod-evnw, G2).

These do NOT skip when bwrap is missing: the gate must be decisive, so a host
without bwrap fails here loudly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks.hard.suite_b import sandbox as sb
from gpumod.benchmarks.hard.suite_b.sandbox import (
    BwrapSandbox,
    SandboxUnavailable,
    collect_workspace,
    scorable_files,
    truncate_output,
)

if TYPE_CHECKING:
    from pathlib import Path

_NET_PROBE = (
    'python -c "import socket\n'
    "try:\n"
    "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
    "    print('CONNECTED')\n"
    "except OSError as e:\n"
    "    print('errno', e.errno)\""
)


@pytest.fixture(scope="module")
def sandbox() -> BwrapSandbox:
    return BwrapSandbox()


def test_bwrap_sandbox_has_no_network(sandbox: BwrapSandbox, tmp_path: Path) -> None:
    result = sandbox.exec_bash(tmp_path, _NET_PROBE, timeout_s=20)
    assert "CONNECTED" not in result.output
    assert "errno 101" in result.output
    assert result.exit_code == 0


def test_bash_runs_in_workspace_with_scrubbed_env(sandbox: BwrapSandbox, tmp_path: Path) -> None:
    (tmp_path / "marker.txt").write_text("hello", encoding="utf-8")
    result = sandbox.exec_bash(
        tmp_path, "pwd; cat marker.txt; echo; echo HOME=$HOME; env | grep -ci proxy", timeout_s=20
    )
    assert result.output.splitlines()[:3] == ["/work", "hello", "HOME=/work"]
    assert result.output.splitlines()[3] == "0"


def test_bash_writes_land_in_workspace(sandbox: BwrapSandbox, tmp_path: Path) -> None:
    sandbox.exec_bash(tmp_path, "mkdir -p pkg && echo 'x = 1' > pkg/mod.py", timeout_s=20)
    assert (tmp_path / "pkg" / "mod.py").read_text(encoding="utf-8") == "x = 1\n"


def test_bash_exit_code_and_timeout(sandbox: BwrapSandbox, tmp_path: Path) -> None:
    assert sandbox.exec_bash(tmp_path, "exit 3", timeout_s=20).exit_code == 3
    slow = sandbox.exec_bash(tmp_path, "echo start; sleep 30", timeout_s=1)
    assert slow.timed_out
    assert slow.exit_code is None
    assert "start" in slow.output


def test_refuses_to_run_without_bwrap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sb.shutil, "which", lambda _name: None)
    with pytest.raises(SandboxUnavailable):
        BwrapSandbox()


def test_broken_bwrap_is_unavailable(tmp_path: Path) -> None:
    fake = tmp_path / "bwrap"
    fake.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fake.chmod(0o755)
    with pytest.raises(SandboxUnavailable):
        BwrapSandbox(bwrap=str(fake))


def test_hidden_tests_score_by_declared_names(sandbox: BwrapSandbox) -> None:
    files = {"pkg/__init__.py": "", "pkg/m.py": "def f(x):\n    return x + 1\n"}
    tests = (
        "from pkg.m import f\n\n\n"
        "def test_a():\n    assert f(1) == 2\n\n\n"
        "def test_b():\n    assert f(1) == 3\n"
    )
    result = sandbox.run_hidden(files, tests, ("test_a", "test_b", "test_missing"))
    assert result.passed == ("test_a",)
    assert result.failed == ("test_b", "test_missing")
    assert result.tests_total == 3
    assert result.error is None


def test_hidden_tests_have_no_network(sandbox: BwrapSandbox) -> None:
    tests = (
        "import socket\n\nimport pytest\n\n\n"
        "def test_offline():\n"
        "    with pytest.raises(OSError):\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
    )
    assert sandbox.run_hidden({}, tests, ("test_offline",)).passed == ("test_offline",)


def test_truncate_output_keeps_head_and_tail() -> None:
    text = "H" * 6000 + "M" * 6000 + "T" * 6000
    out = truncate_output(text, limit=8192)
    assert len(out) <= 8192 + 200
    assert out.startswith("H")
    assert out.endswith("T")
    assert "truncated" in out
    assert truncate_output("short", limit=8192) == "short"


def test_collect_workspace_drops_protected_symlinks_and_caches(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text("import os\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "pkg" / "__pycache__").mkdir()
    (tmp_path / "pkg" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"\x00\x01")
    (tmp_path / "link.py").symlink_to("/etc/hostname")
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfe\x00")
    assert collect_workspace(tmp_path) == {"pkg/a.py": "A = 1\n"}


def test_scorable_files_filters_protected_names() -> None:
    files = {"pkg/a.py": "A", "tests/test_a.py": "x", "conftest.py": "y", "x.pth": "z"}
    assert scorable_files(files) == {"pkg/a.py": "A"}
