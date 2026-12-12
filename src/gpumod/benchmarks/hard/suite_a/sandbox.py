"""Subprocess sandbox for suite A hidden tests (gpumod-qui4, Design 2).

Same execution model as the frozen ``PytestValidator`` (tempdir,
``sys.executable -m pytest``, ``check=False``, ``TimeoutExpired`` -> error),
plus what suite A needs and that validator cannot give: any number of files
(packages), per-test pass/fail by NAME from ``--junitxml``, and a per-test
timeout (pytest-timeout) so one hanging test costs only itself.

The denominator is always the declared test names, never parsed output:
collection errors and missing tests count as failures.

Trust level: the same as ``PytestValidator`` - a subprocess in a tempdir, no
network isolation. Acceptable for an operator-run local bench.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

HIDDEN_TEST_FILE = "test_hidden.py"
_JUNIT = "junit.xml"

# Basenames a caller may never write into the sandbox: they would change how
# pytest collects or how the interpreter starts.
_PROTECTED = (
    "conftest.py",
    "test_*.py",
    "*_test.py",
    "sitecustomize.py",
    "usercustomize.py",
    "*.pth",
    "pytest.ini",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
)


@dataclass(frozen=True)
class SandboxResult:
    """Per-name outcome of one hidden-test run."""

    passed: tuple[str, ...]  # declared names that passed
    failed: tuple[str, ...]  # declared names that did not pass (incl. missing from the XML)
    tests_total: int  # len(declared names), never parsed from output
    error: str | None  # "run timeout", "no junit xml", ...; None on a normal run
    duration_s: float
    per_test_timeout: bool

    @property
    def score(self) -> float:
        return len(self.passed) / self.tests_total if self.tests_total else 0.0


class HiddenTestRunner(Protocol):
    """Runs hidden tests against a workspace of files."""

    def run(
        self, files: Mapping[str, str], test_code: str, test_names: Sequence[str]
    ) -> SandboxResult: ...


def check_file_key(path: str) -> None:
    """Raise ``ValueError`` for an unsafe or protected sandbox file key."""
    if not path or path.startswith("/") or "\\" in path or ".." in path.split("/"):
        raise ValueError(f"sandbox refused unsafe path: {path!r}")
    base = PurePosixPath(path).name
    if any(fnmatch.fnmatchcase(base, pattern) for pattern in _PROTECTED):
        raise ValueError(f"sandbox refused protected file name: {path!r}")


def _passed_names(xml_path: Path) -> set[str]:
    """Names of testcases with no failure/error/skipped child."""
    root = ET.parse(xml_path).getroot()  # noqa: S314 - XML written by our own pytest run
    passed: set[str] = set()
    for case in root.iter("testcase"):
        if any(child.tag in ("failure", "error", "skipped") for child in case):
            continue
        name = case.get("name")
        if name:
            passed.add(name)
    return passed


class PytestSandbox:
    """``HiddenTestRunner`` running pytest in a subprocess over a temp workspace."""

    def __init__(self, *, per_test_timeout_s: float = 5.0, run_timeout_s: float = 90.0) -> None:
        self.per_test_timeout_s = per_test_timeout_s
        self.run_timeout_s = run_timeout_s

    def _argv(self, tmp: Path, per_test: bool) -> list[str]:
        argv = [
            sys.executable,
            "-I",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            str(tmp),
            "--junitxml",
            str(tmp / _JUNIT),
            HIDDEN_TEST_FILE,
        ]
        if per_test:
            argv += ["-p", "pytest_timeout", "--timeout", str(self.per_test_timeout_s)]
        return argv

    def run(
        self, files: Mapping[str, str], test_code: str, test_names: Sequence[str]
    ) -> SandboxResult:
        for path in files:
            check_file_key(path)
        names = tuple(test_names)
        per_test = importlib.util.find_spec("pytest_timeout") is not None
        start = time.perf_counter()
        error: str | None = None
        passed_set: set[str] = set()
        with tempfile.TemporaryDirectory(prefix="gpumod-suite-a-") as tmp_str:
            tmp = Path(tmp_str)
            for path, source in files.items():
                target = tmp / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(source, encoding="utf-8")
            (tmp / HIDDEN_TEST_FILE).write_text(test_code, encoding="utf-8")
            env = {
                "PATH": os.environ.get("PATH", ""),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HOME": str(tmp),
            }
            try:
                subprocess.run(  # noqa: S603 - fixed argv, our own interpreter
                    self._argv(tmp, per_test),
                    cwd=tmp,
                    check=False,
                    capture_output=True,
                    timeout=self.run_timeout_s,
                    env=env,
                )
                junit = tmp / _JUNIT
                if junit.is_file():
                    passed_set = _passed_names(junit)
                else:
                    error = "no junit xml"
            except subprocess.TimeoutExpired:
                error = "run timeout"
            except ET.ParseError:
                error = "unparseable junit xml"
            except OSError as exc:
                error = f"sandbox os error: {exc.__class__.__name__}"
        passed = tuple(n for n in names if n in passed_set)
        failed = tuple(n for n in names if n not in passed_set)
        return SandboxResult(
            passed=passed,
            failed=failed,
            tests_total=len(names),
            error=error,
            duration_s=time.perf_counter() - start,
            per_test_timeout=per_test,
        )
