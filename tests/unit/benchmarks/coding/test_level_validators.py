"""Tests for level definitions and pytest-based validators.

TDD Phase: RED - Write failing tests first.
"""

from __future__ import annotations

import pytest

from gpumod.benchmarks.coding.levels import _pinned_python


@pytest.fixture(autouse=True)
def _clear_pin_cache() -> None:
    """Freeze and reset the lru_cache around every pin-resolution test."""
    _pinned_python.cache_clear()
    yield
    _pinned_python.cache_clear()


# ---------------------------------------------------------------------------
# _pinned_python hardening tests (gpumod-szc9)
# ---------------------------------------------------------------------------


def test_pinned_python_rejects_interpreter_without_pytest(monkeypatch, tmp_path) -> None:
    """A PATH interpreter without pytest fails the probe; the next candidate wins."""
    import subprocess

    from gpumod.benchmarks.coding import levels

    env_bin = tmp_path / "bin"
    env_bin.mkdir()
    path_hit = env_bin / "path-python3.13"
    env_python = env_bin / "python3.13"
    for candidate in (path_hit, env_python):
        candidate.touch()

    fake_which = {"python3.13": str(path_hit), "uv": str(tmp_path / "uv")}
    monkeypatch.setattr(levels.shutil, "which", fake_which.get)

    def fake_run(argv, **kwargs):
        if "pytest" in argv[2]:
            # The PATH hit has no pytest: probe fails like "No module named pytest".
            if argv[0] == str(path_hit):
                return subprocess.CompletedProcess(
                    argv, 1, stdout="", stderr="No module named pytest"
                )
            return subprocess.CompletedProcess(argv, 0, stdout="(3, 13)", stderr="")
        # uv prefix resolution: print(sys.prefix)
        return subprocess.CompletedProcess(argv, 0, stdout=f"{tmp_path}\n", stderr="")

    monkeypatch.setattr(levels.subprocess, "run", fake_run)

    assert _pinned_python() == str(env_python)


def test_pinned_python_verifies_version(monkeypatch, tmp_path) -> None:
    """The probe, not the filename, decides: a wrong-version candidate is rejected."""
    import subprocess

    from gpumod.benchmarks.coding import levels

    env_bin = tmp_path / "bin"
    env_bin.mkdir()
    (env_bin / "python3.13").touch()
    (env_bin / "python").touch()

    fake_which = {"uv": str(tmp_path / "uv")}
    monkeypatch.setattr(levels.shutil, "which", fake_which.get)

    def fake_run(argv, **kwargs):
        if "pytest" in argv[2]:
            # bin/python3.13 reports the wrong version; bin/python reports the right one.
            version = "(3, 12)" if argv[0].endswith("bin/python3.13") else "(3, 13)"
            return subprocess.CompletedProcess(argv, 0, stdout=version, stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout=f"{tmp_path}\n", stderr="")

    monkeypatch.setattr(levels.subprocess, "run", fake_run)

    pin = _pinned_python()

    assert pin == str(env_bin / "python")
    assert pin.endswith("bin/python"), "resolution required the version probe"


def test_pinned_python_missing_raises_path_free(monkeypatch, tmp_path) -> None:
    """With no candidate anywhere the RuntimeError message contains no path."""
    import subprocess

    from gpumod.benchmarks.coding import levels

    # Scenario 1: nothing on PATH at all.
    monkeypatch.setattr(levels.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError) as excinfo:
        _pinned_python()
    assert "/" not in str(excinfo.value)

    # Scenario 2: uv exists but its fallback resolves nothing usable.
    monkeypatch.setattr(levels.shutil, "which", {"uv": str(tmp_path / "uv")}.get)
    monkeypatch.setattr(
        levels.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 1, stdout="", stderr=""),
    )
    with pytest.raises(RuntimeError) as excinfo:
        _pinned_python()
    assert "/" not in str(excinfo.value)


def test_pinned_python_probe_broken_candidate_falls_through(monkeypatch, tmp_path) -> None:
    """A PATH hit whose probe raises OSError falls through to the uv prefix candidate."""
    import subprocess

    from gpumod.benchmarks.coding import levels

    env_bin = tmp_path / "bin"
    env_bin.mkdir()
    broken_path_hit = env_bin / "broken-python3.13"
    prefix_python = env_bin / "python3.13"
    broken_path_hit.touch()
    prefix_python.touch()

    fake_which = {"python3.13": str(broken_path_hit), "uv": str(tmp_path / "uv")}
    monkeypatch.setattr(levels.shutil, "which", fake_which.get)

    def fake_run(argv, **kwargs):
        if argv[0] == str(broken_path_hit):
            # exec bit with a bad shebang: spawning the candidate raises OSError.
            raise FileNotFoundError(2, "No such file or directory")
        if "pytest" in argv[2]:
            return subprocess.CompletedProcess(argv, 0, stdout="(3, 13)", stderr="")
        # uv prefix resolution: print(sys.prefix)
        return subprocess.CompletedProcess(argv, 0, stdout=f"{tmp_path}\n", stderr="")

    monkeypatch.setattr(levels.subprocess, "run", fake_run)

    assert _pinned_python() == str(prefix_python)


def test_pinned_python_probe_hang_rejected(monkeypatch, tmp_path) -> None:
    """A wedged interpreter that hangs the probe fails resolution with a path-free error."""
    import subprocess

    from gpumod.benchmarks.coding import levels

    env_bin = tmp_path / "bin"
    env_bin.mkdir()
    (env_bin / "python3.13").touch()

    fake_which = {"python3.13": str(env_bin / "python3.13"), "uv": str(tmp_path / "uv")}
    monkeypatch.setattr(levels.shutil, "which", fake_which.get)

    def fake_run(argv, **kwargs):
        # Every probe (both the PATH hit and the uv prefix candidates) wedges.
        if len(argv) > 2 and "pytest" in argv[2]:
            raise subprocess.TimeoutExpired(argv[0], 60)
        # uv prefix resolution: print(sys.prefix)
        return subprocess.CompletedProcess(argv, 0, stdout=f"{tmp_path}\n", stderr="")

    monkeypatch.setattr(levels.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as excinfo:
        _pinned_python()
    assert "/" not in str(excinfo.value)


def test_validator_spawn_oserror_sanitized(monkeypatch) -> None:
    """An OSError at spawn names the exception type only, with no machine path."""
    from gpumod.benchmarks.coding import levels

    monkeypatch.setattr(levels, "_pinned_python", lambda: "/opt/fake/pinned/python3.13")

    def fake_run(argv, **kwargs):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(levels.subprocess, "run", fake_run)

    result = levels.PytestValidator().validate("x = 1", "def test_ok(): pass")

    assert result.passed is False
    assert result.error == "interpreter spawn failed: FileNotFoundError"
    assert "/" not in (result.error or "")


# ---------------------------------------------------------------------------
# LevelDefinition tests
# ---------------------------------------------------------------------------


class TestLevelDefinition:
    """Tests for LevelDefinition dataclass."""

    def test_level_definition_exists(self) -> None:
        """LevelDefinition dataclass exists in levels module."""
        from gpumod.benchmarks.coding.levels import LevelDefinition

        assert LevelDefinition is not None

    def test_level_has_detailed_prompt(self) -> None:
        """Level definition has detailed prompt (500+ chars)."""
        from gpumod.benchmarks.coding.levels import LevelDefinition

        level = LevelDefinition(
            level=1,
            name="Test Level",
            points=25,
            prompt="x" * 500,
            test_code="def test_example(): pass",
        )

        assert len(level.prompt) >= 500

    def test_level_has_test_code(self) -> None:
        """Level definition includes pytest test code."""
        from gpumod.benchmarks.coding.levels import LevelDefinition

        level = LevelDefinition(
            level=1,
            name="Test Level",
            points=25,
            prompt="x" * 500,
            test_code="def test_basic(): assert True",
        )

        assert "def test_" in level.test_code


# ---------------------------------------------------------------------------
# PytestValidator tests
# ---------------------------------------------------------------------------


class TestPytestValidator:
    """Tests for PytestValidator that runs generated code through pytest."""

    def test_validator_exists(self) -> None:
        """PytestValidator class exists."""
        from gpumod.benchmarks.coding.levels import PytestValidator

        assert PytestValidator is not None

    def test_validate_returns_result_with_passed(self) -> None:
        """Validator returns result with passed flag."""
        from gpumod.benchmarks.coding.levels import PytestValidator

        validator = PytestValidator()

        # Valid code that passes tests
        code = """
def add(a, b):
    return a + b
"""
        test_code = """
def test_add():
    from solution import add
    assert add(1, 2) == 3
"""
        result = validator.validate(code, test_code)

        assert hasattr(result, "passed")
        assert isinstance(result.passed, bool)

    def test_validate_returns_partial_score(self) -> None:
        """Validator returns partial score based on test pass rate."""
        from gpumod.benchmarks.coding.levels import PytestValidator

        validator = PytestValidator()

        # Code that passes some tests
        code = """
def add(a, b):
    return a + b

def subtract(a, b):
    return a  # Bug: should be a - b
"""
        test_code = """
def test_add():
    from solution import add
    assert add(1, 2) == 3

def test_subtract():
    from solution import subtract
    assert subtract(5, 3) == 2
"""
        result = validator.validate(code, test_code)

        # Should have partial score (1/2 tests pass = 0.5)
        assert hasattr(result, "pass_rate")
        assert 0 <= result.pass_rate <= 1

    def test_validate_handles_syntax_errors(self) -> None:
        """Validator handles code with syntax errors gracefully."""
        from gpumod.benchmarks.coding.levels import PytestValidator

        validator = PytestValidator()

        # Invalid Python syntax
        code = "def broken(:"
        test_code = """
def test_broken():
    from solution import broken
    broken()
"""

        result = validator.validate(code, test_code)

        assert result.passed is False
        assert result.pass_rate == 0.0
        assert result.error is not None

    def test_validate_has_timeout(self) -> None:
        """Validator times out on infinite loops."""
        from gpumod.benchmarks.coding.levels import PytestValidator

        validator = PytestValidator(timeout_seconds=1)

        # Code with infinite loop
        code = """
def infinite():
    while True:
        pass
"""
        test_code = """
def test_infinite():
    from solution import infinite
    infinite()
"""
        result = validator.validate(code, test_code)

        # Should timeout and fail
        assert result.passed is False
        assert "timeout" in (result.error or "").lower()


# ---------------------------------------------------------------------------
# ValidationResult tests
# ---------------------------------------------------------------------------


class TestValidationResult:
    """Tests for ValidationResult dataclass."""

    def test_result_has_required_fields(self) -> None:
        """ValidationResult has all required fields."""
        from gpumod.benchmarks.coding.levels import ValidationResult

        result = ValidationResult(
            passed=True,
            pass_rate=1.0,
            tests_passed=5,
            tests_total=5,
            error=None,
        )

        assert result.passed is True
        assert result.pass_rate == 1.0
        assert result.tests_passed == 5
        assert result.tests_total == 5
        assert result.error is None


# ---------------------------------------------------------------------------
# Level Registry tests
# ---------------------------------------------------------------------------


class TestLevelRegistry:
    """Tests for LEVEL_REGISTRY that allows adding levels without modifying runner."""

    def test_registry_exists(self) -> None:
        """LEVEL_REGISTRY exists in levels module."""
        from gpumod.benchmarks.coding.levels import LEVEL_REGISTRY

        assert LEVEL_REGISTRY is not None
        assert isinstance(LEVEL_REGISTRY, dict)

    def test_registry_has_default_levels(self) -> None:
        """Registry has default levels (1-5)."""
        from gpumod.benchmarks.coding.levels import LEVEL_REGISTRY

        assert 1 in LEVEL_REGISTRY
        assert 5 in LEVEL_REGISTRY

    def test_can_register_new_level(self) -> None:
        """Can register a new level without modifying runner."""
        from gpumod.benchmarks.coding.levels import (
            LevelDefinition,
            register_level,
        )

        # Register a custom level
        custom_level = LevelDefinition(
            level=99,
            name="Custom Level",
            points=50,
            prompt="x" * 500,
            test_code="def test_custom(): pass",
        )

        register_level(custom_level)

        from gpumod.benchmarks.coding.levels import LEVEL_REGISTRY

        assert 99 in LEVEL_REGISTRY
        assert LEVEL_REGISTRY[99].name == "Custom Level"

        # Clean up
        del LEVEL_REGISTRY[99]

    def test_get_level_returns_definition(self) -> None:
        """get_level() returns LevelDefinition by level number."""
        from gpumod.benchmarks.coding.levels import get_level

        level = get_level(1)

        assert level is not None
        assert level.level == 1


# ---------------------------------------------------------------------------
# Default level prompts tests
# ---------------------------------------------------------------------------


class TestDefaultLevelPrompts:
    """Tests for default level prompts (L1-L5)."""

    def test_level_1_has_detailed_prompt(self) -> None:
        """Level 1 (Basic Queue) has detailed prompt."""
        from gpumod.benchmarks.coding.levels import get_level

        level = get_level(1)

        assert len(level.prompt) >= 500
        assert "job" in level.prompt.lower() or "queue" in level.prompt.lower()

    def test_level_1_has_test_code(self) -> None:
        """Level 1 has pytest test code."""
        from gpumod.benchmarks.coding.levels import get_level

        level = get_level(1)

        assert "def test_" in level.test_code
        assert "add_job" in level.test_code or "get_result" in level.test_code

    def test_all_levels_have_valid_prompts(self) -> None:
        """All default levels (1-5) have valid prompts."""
        from gpumod.benchmarks.coding.levels import LEVEL_REGISTRY

        for level_num in [1, 2, 3, 4, 5]:
            level = LEVEL_REGISTRY[level_num]
            assert len(level.prompt) >= 500, f"Level {level_num} prompt too short"
            assert "def test_" in level.test_code, f"Level {level_num} missing tests"


# ---------------------------------------------------------------------------
# Interpreter pin tests (gpumod-x91u)
# ---------------------------------------------------------------------------

# Canonical bad-annotation code (20260603 gemma4-12b row snippet): typing.Callable
# rejects a bare list at def time on Python <= 3.13; 3.14 defers annotations (PEP 649).
_BAD_ANNOTATION_CODE = (
    "from typing import Callable\n\n\n"
    "def run(cb: Callable[[dict]]) -> dict:\n"
    "    return cb({'n': 1})\n"
)


def test_pytest_validator_pins_interpreter(monkeypatch, tmp_path) -> None:
    """The pytest subprocess argv uses the pinned 3.13 binary, not sys.executable."""
    import subprocess
    import sys

    from gpumod.benchmarks.coding import levels

    pin = levels._pinned_python()
    assert "3.13" in pin

    captured = []

    def fake_run(argv, **kwargs):
        captured.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="1 passed", stderr="")

    monkeypatch.setattr(levels.subprocess, "run", fake_run)

    result = levels.PytestValidator().validate(
        "x = 1", "def test_ok():\n    from solution import x\n    assert x == 1\n"
    )

    assert result.passed is True
    assert captured, "validate did not run a subprocess"
    assert captured[0][0] == pin
    assert captured[0][0] != sys.executable


def test_annotation_split_by_interpreter(tmp_path) -> None:
    """The same bad-annotation code fails under the pinned 3.13 and imports under 3.14."""
    import shutil
    import subprocess

    import pytest

    from gpumod.benchmarks.coding.levels import PytestValidator, _pinned_python

    pin = _pinned_python()

    # Under the pinned 3.13 the validator fails the code: the annotation is
    # evaluated at def time and importing the solution raises.
    result = PytestValidator().validate(
        _BAD_ANNOTATION_CODE,
        "def test_run():\n    from solution import run\n    assert run({'n': 1}) == {'n': 1}\n",
    )
    assert result.passed is False
    assert result.error is not None

    # Import-level split, identical mechanism on both interpreters.
    (tmp_path / "solution.py").write_text(_BAD_ANNOTATION_CODE)
    run = subprocess.run
    under_313 = run(
        [pin, "-c", "import solution"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert under_313.returncode != 0
    assert "TypeError" in under_313.stderr

    py314 = shutil.which("python3.14")
    if py314 is None:
        pytest.skip("no Python 3.14 interpreter available")
    under_314 = run(
        [py314, "-c", "import solution"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert under_314.returncode == 0, under_314.stderr
