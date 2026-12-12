"""PytestSandbox: hidden tests in a subprocess, per-test names and timeouts (gpumod-qui4)."""

from __future__ import annotations

import textwrap

import pytest

from gpumod.benchmarks.hard.suite_a.sandbox import HiddenTestRunner, PytestSandbox, SandboxResult

SOLUTION = "def add(a, b):\n    return a + b\n"

TESTS = textwrap.dedent(
    """
    from solution import add


    def test_one():
        assert add(1, 1) == 2


    def test_two():
        assert add(2, 2) == 4


    def test_three():
        assert add(0, 0) == 0
    """
)
NAMES = ("test_one", "test_two", "test_three")


def test_sandbox_satisfies_runner_protocol() -> None:
    runner: HiddenTestRunner = PytestSandbox()
    assert isinstance(runner, PytestSandbox)


def test_passing_tests_counted_by_declared_name() -> None:
    res = PytestSandbox().run({"solution.py": SOLUTION}, TESTS, NAMES)
    assert res.passed == NAMES
    assert res.failed == ()
    assert res.tests_total == 3
    assert res.error is None
    assert res.score == 1.0
    assert res.duration_s >= 0


def test_failing_test_lowers_score_not_denominator() -> None:
    wrong = "def add(a, b):\n    return a + b if a else 99\n"
    res = PytestSandbox().run({"solution.py": wrong}, TESTS, NAMES)
    assert res.passed == ("test_one", "test_two")
    assert res.failed == ("test_three",)
    assert res.tests_total == 3
    assert res.score == pytest.approx(2 / 3)


def test_import_error_scores_zero_with_declared_total() -> None:
    res = PytestSandbox().run({"solution.py": "def add(:\n"}, TESTS, NAMES)
    assert res.passed == ()
    assert res.failed == NAMES
    assert res.tests_total == 3
    assert res.score == 0.0


def test_hanging_test_times_out_alone_and_others_keep_passing() -> None:
    tests = TESTS + textwrap.dedent(
        """

        def test_hang():
            import threading
            lock = threading.Lock()
            lock.acquire()
            lock.acquire()
        """
    )
    names = (*NAMES, "test_hang")
    res = PytestSandbox(per_test_timeout_s=1.0).run({"solution.py": SOLUTION}, tests, names)
    assert res.per_test_timeout is True
    assert res.passed == NAMES
    assert res.failed == ("test_hang",)
    assert res.error is None
    assert res.score == pytest.approx(3 / 4)


def test_run_timeout_returns_zero_with_error() -> None:
    tests = "import time\n\n\ndef test_slow():\n    time.sleep(30)\n"
    sandbox = PytestSandbox(per_test_timeout_s=60.0, run_timeout_s=1.0)
    res = sandbox.run({"solution.py": SOLUTION}, tests, ("test_slow",))
    assert res.passed == ()
    assert res.failed == ("test_slow",)
    assert res.error == "run timeout"
    assert res.score == 0.0


@pytest.mark.parametrize(
    "name",
    [
        "conftest.py",
        "test_x.py",
        "pkg/x_test.py",
        "sitecustomize.py",
        "a.pth",
        "pytest.ini",
        "../x.py",
        "/abs.py",
        "pkg\\x.py",
        "pkg/conftest.py",
        "pyproject.toml",
    ],
)
def test_refuses_protected_or_unsafe_file_names(name: str) -> None:
    with pytest.raises(ValueError, match="refused"):
        PytestSandbox().run({"solution.py": SOLUTION, name: "x = 1\n"}, TESTS, NAMES)


def test_writes_nested_package_paths() -> None:
    files = {
        "pkg/__init__.py": "from pkg.core import add\n",
        "pkg/core.py": "def add(a, b):\n    return a + b\n",
    }
    tests = "from pkg import add\n\n\ndef test_pkg():\n    assert add(1, 2) == 3\n"
    res = PytestSandbox().run(files, tests, ("test_pkg",))
    assert res.passed == ("test_pkg",)
    assert res.score == 1.0


def test_undeclared_tests_do_not_count() -> None:
    tests = TESTS + "\n\ndef test_extra():\n    assert True\n"
    res = PytestSandbox().run({"solution.py": SOLUTION}, tests, ("test_one", "test_missing"))
    assert res.passed == ("test_one",)
    assert res.failed == ("test_missing",)
    assert res.tests_total == 2
    assert res.score == 0.5


def test_score_of_empty_result_is_zero() -> None:
    res = SandboxResult(
        passed=(), failed=(), tests_total=0, error=None, duration_s=0.0, per_test_timeout=True
    )
    assert res.score == 0.0
