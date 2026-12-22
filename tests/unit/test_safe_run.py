"""Guard tests for scripts/safe-run.sh — the bounded-memory wrapper.

Why this exists (2026-12-21 incident): an ad-hoc helper on the 16 GB dGPU host
read a garbage length out of a model file and tried to allocate it. With ~69 GB of
swap the kernel did not OOM-kill the process — it thrashed and the whole desktop
froze until a hard reboot, with no kernel log. A systemd user scope with
``MemoryMax`` and ``MemorySwapMax=0`` turns that class of runaway into an instant
SIGKILL of the offending process tree.

These are static checks on the wrapper's contract plus exit-code behaviour that
needs no GPU. The memory-ceiling behaviour itself is exercised where a user systemd
session exists (``scripts/safe-run.sh --mem 256M -- python -c ...`` → 137).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "safe-run.sh"


def _text() -> str:
    return _SCRIPT.read_text()


def test_wrapper_exists_and_is_executable() -> None:
    assert _SCRIPT.is_file()
    assert _SCRIPT.stat().st_mode & 0o111


def test_scope_disables_swap_and_sets_a_memory_ceiling() -> None:
    text = _text()
    assert "MemoryMax=" in text
    assert "MemorySwapMax=0" in text
    assert "systemd-run --user --scope" in text


def test_defaults_are_bounded() -> None:
    text = _text()
    assert "SAFE_MEM:-1G" in text
    assert "SAFE_TIME:-600" in text
    assert "RuntimeMaxSec=" in text


def test_has_a_no_systemd_fallback_with_ulimit() -> None:
    assert "ulimit -v" in _text()


def test_no_command_prints_usage_and_exits_2() -> None:
    res = subprocess.run(  # noqa: S603 -- the repo's own script, fixed argv
        [str(_SCRIPT)], capture_output=True, text=True, timeout=30, check=False
    )
    assert res.returncode == 2
    assert "usage:" in res.stderr.lower()


def test_runs_a_small_command_and_propagates_its_exit_code() -> None:
    ok = subprocess.run(  # noqa: S603 -- the repo's own script, fixed argv
        [str(_SCRIPT), "--", "python3", "-c", "print('safe-run-ok')"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert ok.returncode == 0
    assert "safe-run-ok" in ok.stdout

    bad = subprocess.run(  # noqa: S603 -- the repo's own script, fixed argv
        [str(_SCRIPT), "--", "python3", "-c", "import sys; sys.exit(3)"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert bad.returncode == 3
