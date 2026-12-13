"""Network-less bwrap sandbox for suite B: the agent's ``bash`` and the hidden tests (gpumod-evnw).

Measured on the eGPU host (2026-12-12): unprivileged ``unshare --user --net``
is refused, ``bwrap --unshare-net`` works and a socket connect inside it fails
with errno 101 (ENETUNREACH). So bwrap is the only isolation used, and a
missing or broken bwrap raises :class:`SandboxUnavailable` (an infrastructure
failure, no record). There is no unsandboxed fallback.

Layout inside the sandbox: the per-item workspace is bound read-write at
``/work`` (also ``HOME`` and the cwd); ``/usr`` and the interpreter prefixes
are read-only, so ``python -m pytest`` is available; ``/tmp`` is a fresh
tmpfs; the environment is cleared (no proxy or credential variables).

Hidden tests run under the same model as ``suite_a.sandbox.PytestSandbox``:
per-test timeout (pytest-timeout), pass/fail by name from ``--junitxml``, and
the declared names as the denominator.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

from gpumod.benchmarks.hard.suite_a.sandbox import SandboxResult, check_file_key

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

WORKDIR: Final = "/work"
HIDDEN_TEST_FILE: Final = "test_hidden.py"
OUTPUT_LIMIT: Final = 8192  # bytes of tool output returned to the model
_JUNIT: Final = ".hidden-junit.xml"
_MAX_FILE_BYTES: Final = 512 * 1024
_SKIP_DIRS: Final = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})

__all__ = [
    "HIDDEN_TEST_FILE",
    "OUTPUT_LIMIT",
    "WORKDIR",
    "BashRunner",
    "BwrapSandbox",
    "ExecResult",
    "HiddenRunner",
    "SandboxResult",
    "SandboxUnavailable",
    "SuiteBSandbox",
    "collect_workspace",
    "scorable_files",
    "truncate_output",
]


class SandboxUnavailable(RuntimeError):  # noqa: N818 - name fixed by the ticket design
    """bwrap is missing or cannot create the sandbox (infrastructure failure)."""


@dataclass(frozen=True)
class ExecResult:
    """One ``bash`` command: exit code (None on timeout) and combined output."""

    exit_code: int | None
    output: str
    timed_out: bool


class BashRunner(Protocol):
    """Runs one shell command inside the sandbox over a workspace directory."""

    def exec_bash(self, workspace: Path, command: str, *, timeout_s: float) -> ExecResult: ...


class HiddenRunner(Protocol):
    """Runs the hidden tests against a set of files."""

    def run_hidden(
        self, files: Mapping[str, str], test_code: str, test_names: Sequence[str]
    ) -> SandboxResult: ...


class SuiteBSandbox(BashRunner, HiddenRunner, Protocol):
    """Both sandbox roles: the agent's ``bash`` and the hidden-test run."""


def truncate_output(text: str, *, limit: int = OUTPUT_LIMIT) -> str:
    """``text`` cut to about ``limit`` characters, keeping head and tail with a marker."""
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n[... {cut} characters truncated ...]\n{text[-tail:]}"


def scorable_files(files: Mapping[str, str]) -> dict[str, str]:
    """``files`` without protected or unsafe keys (tests, conftest, .pth, ...)."""
    out: dict[str, str] = {}
    for path, source in files.items():
        try:
            check_file_key(path)
        except ValueError:
            continue
        out[path] = source
    return out


def collect_workspace(root: Path) -> dict[str, str]:
    """The scorable text files of a final workspace.

    Symlinks, caches, hidden directories, non-UTF-8 or oversized files and
    protected names (anything the agent's ``bash`` may have planted to change
    test collection) are dropped.
    """
    files: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.is_symlink() or not path.is_file():
                continue
            if path.stat().st_size > _MAX_FILE_BYTES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            files[path.relative_to(root).as_posix()] = text
    return scorable_files(files)


def _ro_prefixes() -> list[str]:
    prefixes: list[str] = []
    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        real = str(Path(prefix).resolve())
        if real == "/usr" or real.startswith("/usr/") or real in prefixes:
            continue
        prefixes.append(real)
    return prefixes


def _kill(proc: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)


def _passed_names(xml_path: Path) -> set[str]:
    root = ET.parse(xml_path).getroot()  # noqa: S314 - XML written by our own pytest run
    passed: set[str] = set()
    for case in root.iter("testcase"):
        if any(child.tag in ("failure", "error", "skipped") for child in case):
            continue
        name = case.get("name")
        if name:
            passed.add(name)
    return passed


class BwrapSandbox:
    """``BashRunner`` + ``HiddenRunner`` over bubblewrap with no network."""

    def __init__(
        self,
        *,
        bwrap: str | None = None,
        per_test_timeout_s: float = 5.0,
        run_timeout_s: float = 120.0,
    ) -> None:
        found = bwrap if bwrap is not None else shutil.which("bwrap")
        if found is None:
            raise SandboxUnavailable("bwrap not found on PATH; suite B never runs unsandboxed")
        self.bwrap = found
        self.per_test_timeout_s = per_test_timeout_s
        self.run_timeout_s = run_timeout_s
        self._probe()

    def _argv(self, workspace: Path) -> list[str]:
        venv_bin = str(Path(sys.prefix).resolve() / "bin")
        argv = [
            self.bwrap,
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/sbin", "/sbin",
            "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
        ]  # fmt: skip
        for prefix in _ro_prefixes():
            argv += ["--ro-bind", prefix, prefix]
        argv += [
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",  # noqa: S108 - a private tmpfs inside the sandbox
            "--bind", str(workspace), WORKDIR,
            "--unshare-net", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
            "--die-with-parent", "--new-session",
            "--clearenv",
            "--setenv", "HOME", WORKDIR,
            "--setenv", "PATH", f"{venv_bin}:/usr/bin:/bin",
            "--setenv", "LANG", "C.UTF-8",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--chdir", WORKDIR,
            "--",
        ]  # fmt: skip
        return argv

    def _run(
        self, workspace: Path, command: Sequence[str], timeout_s: float, env: Mapping[str, str]
    ) -> ExecResult:
        argv = self._argv(workspace)
        for key, value in env.items():
            argv[-1:-1] = ["--setenv", key, value]
        proc = subprocess.Popen(  # noqa: S603 - fixed argv, sandboxed command
            [*argv, *command],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={},
        )
        try:
            out, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill(proc)
            out, _ = proc.communicate()
            return ExecResult(None, out.decode("utf-8", "replace"), True)
        return ExecResult(proc.returncode, out.decode("utf-8", "replace"), False)

    def _probe(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpumod-suite-b-probe-") as tmp:
            try:
                result = self._run(Path(tmp), ["/usr/bin/true"], 30.0, {})
            except OSError as exc:
                raise SandboxUnavailable(f"cannot execute {self.bwrap}: {exc}") from exc
        if result.exit_code != 0:
            raise SandboxUnavailable(
                f"{self.bwrap} could not create the sandbox "
                f"(exit {result.exit_code}): {result.output.strip()[:500]}"
            )

    def exec_bash(self, workspace: Path, command: str, *, timeout_s: float) -> ExecResult:
        """Run ``command`` with ``/bin/bash -c`` inside the sandbox over ``workspace``."""
        return self._run(workspace, ["/bin/bash", "-c", command], timeout_s, {})

    def run_hidden(
        self, files: Mapping[str, str], test_code: str, test_names: Sequence[str]
    ) -> SandboxResult:
        """Run ``test_code`` against ``files`` in a fresh sandboxed workspace."""
        for path in files:
            check_file_key(path)
        names = tuple(test_names)
        start = time.perf_counter()
        error: str | None = None
        passed_set: set[str] = set()
        with tempfile.TemporaryDirectory(prefix="gpumod-suite-b-grade-") as tmp_str:
            tmp = Path(tmp_str)
            for path, source in files.items():
                target = tmp / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(source, encoding="utf-8")
            (tmp / HIDDEN_TEST_FILE).write_text(test_code, encoding="utf-8")
            command = [
                sys.executable, "-I", "-m", "pytest", "-q",
                "-p", "no:cacheprovider",
                "-p", "pytest_timeout", "--timeout", str(self.per_test_timeout_s),
                "--rootdir", WORKDIR,
                "--junitxml", f"{WORKDIR}/{_JUNIT}",
                HIDDEN_TEST_FILE,
            ]  # fmt: skip
            env = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
            result = self._run(tmp, command, self.run_timeout_s, env)
            junit = tmp / _JUNIT
            if result.timed_out:
                error = "run timeout"
            elif not junit.is_file():
                error = "no junit xml"
            else:
                try:
                    passed_set = _passed_names(junit)
                except ET.ParseError:
                    error = "unparseable junit xml"
        return SandboxResult(
            passed=tuple(n for n in names if n in passed_set),
            failed=tuple(n for n in names if n not in passed_set),
            tests_total=len(names),
            error=error,
            duration_s=time.perf_counter() - start,
            per_test_timeout=True,
        )
