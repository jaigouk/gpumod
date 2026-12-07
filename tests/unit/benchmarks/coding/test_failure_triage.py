"""Unit tests for the failure triage schema (gpumod-n40t.4, step 1 freeze)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from gpumod.benchmarks.coding.failure_triage import (
    ARTEFACT_REASONS,
    FailureRow,
    RegradeRun,
    StoredGrade,
    TriageFile,
    resolve_max_tokens,
    triage_bench_dir,
)
from gpumod.benchmarks.coding.levels import LevelDefinition, ValidationResult

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def _row(**overrides: object) -> FailureRow:
    """A minimal valid FailureRow (stored failure, errored)."""
    fields: dict[str, object] = {
        "model_id": "m",
        "iteration": 1,
        "level": 4,
        "category": "errored",
        "reasons": ("errored",),
        "regraded_pass": False,
        "artefact_candidate": True,
        "stored": StoredGrade(passed=False, tests_passed=None, tests_total=None, error="boom"),
        "regrade": (),
        "graded_fence": None,
        "fence_count": 0,
        "passing_fences": (),
        "generated_tokens": None,
        "truncated": False,
        "errored": True,
    }
    fields.update(overrides)
    return FailureRow.model_validate(fields)


def _file(**overrides: object) -> TriageFile:
    """A minimal valid TriageFile."""
    fields: dict[str, object] = {
        "grader_version": "fence-v2",
        "bench_dir": "docs/benchmarks/x",
        "runs": 3,
        "max_tokens": 32768,
        "counts_by_category": {
            "errored": 1,
            "no_code": 0,
            "syntax_error": 0,
            "import_error": 0,
            "timeout": 0,
            "test_failure": 0,
        },
        "counts_by_reason": {
            "errored": 1,
            "flaky": 0,
            "grader_drift": 0,
            "other_fence_passes": 0,
            "truncated": 0,
        },
        "artefact_candidates": 1,
        "failures": [_row()],
    }
    fields.update(overrides)
    return TriageFile.model_validate(fields)


def test_failure_row_frozen_extra_forbid() -> None:
    row = _row()
    assert row.model_config.get("frozen") is True
    assert row.model_config.get("extra") == "forbid"
    with pytest.raises(ValidationError, match="frozen|Instance is frozen"):
        row.model_id = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="extra"):
        _row(surprise=1)


def test_triage_file_frozen_extra_forbid() -> None:
    f = _file()
    assert f.model_config.get("frozen") is True
    assert f.model_config.get("extra") == "forbid"
    with pytest.raises(ValidationError, match="frozen|Instance is frozen"):
        f.runs = 5  # type: ignore[misc]
    with pytest.raises(ValidationError, match="extra"):
        _file(surprise=1)


def test_artefact_candidate_mapping_validator() -> None:
    # artefact_candidate == bool(ARTEFACT_REASONS & set(reasons)) is enforced.
    for reasons in ("errored", "flaky", "grader_drift", "other_fence_passes"):
        row = _row(reasons=(reasons,), artefact_candidate=True)  # type: ignore[arg-type]
        assert row.artefact_candidate is True
        with pytest.raises(ValidationError, match="artefact_candidate"):
            _row(reasons=(reasons,), artefact_candidate=False)  # type: ignore[arg-type]
    # truncated alone is real, and a mismatched True is rejected.
    real = _row(
        reasons=("truncated",),
        artefact_candidate=False,
        category="test_failure",
        regrade=(
            RegradeRun(passed=False, tests_passed=1, tests_total=2, error="Some tests failed"),
        ),
        errored=False,
    )
    assert real.artefact_candidate is False
    assert {"errored", "flaky", "grader_drift", "other_fence_passes"} == ARTEFACT_REASONS
    with pytest.raises(ValidationError, match="artefact_candidate"):
        _row(reasons=("truncated",), artefact_candidate=True, errored=False)


# ---------------------------------------------------------------------------
# detectors + CLI (gpumod-n40t.4 steps 3-4)
# ---------------------------------------------------------------------------


_TEST_CODE = "from solution import JobQueue\n\n\ndef test_basic():\n    assert JobQueue\n"
_LEVEL = LevelDefinition(level=4, name="t", points=25, prompt="", test_code=_TEST_CODE)
_FENCE_OK = (
    "```python\nimport threading\n\n\nclass JobQueue:\n"
    "    def __init__(self):\n        self._lock = threading.Lock()\n```\n"
)
_FENCE_PASSING_OTHER = (
    "```python\nPASSMARK = 1\n\n\nclass JobQueue:\n"
    "    def __init__(self):\n        self._lock = mystery\n```\n"
)


class FakeValidator:
    """Validation scripted per code content / call order."""

    def __init__(self, behaviour: str) -> None:
        self.behaviour = behaviour
        self.calls = 0

    def validate(self, code: str, test_code: str) -> ValidationResult:
        self.calls += 1
        if self.behaviour == "flaky":
            self.calls += 0
            passed = self.calls % 2 == 0  # alternates on every run
            return ValidationResult(
                passed=passed,
                pass_rate=1.0 if passed else 0.5,
                tests_passed=2 if passed else 1,
                tests_total=2,
                error=None if passed else "Some tests failed",
            )
        passed = self.behaviour == "pass" or "PASSMARK" in code
        return ValidationResult(
            passed=passed,
            pass_rate=1.0 if passed else 0.0,
            tests_passed=2 if passed else 0,
            tests_total=2,
            error=None if passed else "Some tests failed",
        )


def _make_bench(
    tmp_path: Path,
    model: str = "m1",
    iterations: Iterator[tuple[int, list[dict]]] | None = None,
    levels: list[dict] | None = None,
    artifact: str | None = None,
) -> Path:
    """A minimal bench dir: one result JSON + one level artifact."""
    bench = tmp_path / "bench"
    (bench / "artifacts" / model / "iter_01").mkdir(parents=True)
    result = {
        "model": model,
        "iterations": [
            {
                "iteration": 1,
                "levels": levels
                or [
                    {
                        "level": 4,
                        "validation": {
                            "passed": False,
                            "tests_passed": 0,
                            "tests_total": 2,
                            "error": "Some tests failed",
                        },
                        "generated_tokens": 1000,
                    }
                ],
            }
        ],
    }
    (bench / f"result_{model}.json").write_text(json.dumps(result))
    (bench / "artifacts" / model / "iter_01" / "L4_response.txt").write_text(
        artifact if artifact is not None else _FENCE_OK
    )
    return bench


def _triage(bench: Path, **kw: object) -> TriageFile:
    return triage_bench_dir(bench, max_tokens=32768, validator=FakeValidator("fail"), **kw)


def test_failed_levels_from_stored_validation_only(tmp_path: Path) -> None:
    bench = _make_bench(
        tmp_path,
        levels=[
            {
                "level": 3,
                "validation": {"passed": True, "tests_passed": 2, "tests_total": 2, "error": None},
                "generated_tokens": 100,
            },
            {
                "level": 4,
                "validation": {
                    "passed": False,
                    "tests_passed": 0,
                    "tests_total": 2,
                    "error": "Some tests failed",
                },
                "generated_tokens": 100,
            },
        ],
    )
    f = _triage(bench)
    # The stored PASS on L3 does not become a row even though the regrade of
    # its artifact would fail: rows come from stored validation.passed == false.
    assert [(r.model_id, r.iteration, r.level) for r in f.failures] == [("m1", 1, 4)]


def test_errored_has_empty_regrade_and_is_artefact(tmp_path: Path) -> None:
    bench = _make_bench(tmp_path, artifact="ERROR: server blew up\n")
    f = _triage(bench)
    row = f.failures[0]
    assert row.errored is True
    assert row.regrade == ()
    assert row.reasons == ("errored",)
    assert row.category == "errored"
    assert row.artefact_candidate is True


def test_flaky_when_runs_disagree(tmp_path: Path) -> None:
    bench = _make_bench(tmp_path)
    f = triage_bench_dir(
        bench, max_tokens=32768, runs=3, validator=FakeValidator("flaky"), note=lambda _m: None
    )
    row = f.failures[0]
    assert len(row.regrade) == 3
    assert "flaky" in row.reasons
    assert row.artefact_candidate is True


def test_grader_drift_when_majority_differs_from_stored(tmp_path: Path) -> None:
    bench = _make_bench(tmp_path)
    f = triage_bench_dir(
        bench, max_tokens=32768, runs=3, validator=FakeValidator("pass"), note=lambda _m: None
    )
    row = f.failures[0]
    assert "grader_drift" in row.reasons
    assert row.regraded_pass is True
    assert row.artefact_candidate is True


def test_other_fence_passes_is_artefact(tmp_path: Path) -> None:
    # The pi screen it4 L4 shape: the graded fence fails, another closed
    # python fence passes.
    bench = _make_bench(tmp_path, artifact=_FENCE_OK + "\ntext\n" + _FENCE_PASSING_OTHER)
    f = _triage(bench)
    row = f.failures[0]
    assert "other_fence_passes" in row.reasons
    assert row.artefact_candidate is True
    assert row.graded_fence == 0  # fence-v2: the self-contained first fence
    assert row.fence_count == 2
    assert 1 in row.passing_fences


def test_truncated_alone_is_real(tmp_path: Path) -> None:
    bench = _make_bench(tmp_path)
    # Patch the level's generated_tokens to the cap.
    result = json.loads((bench / "result_m1.json").read_text())
    result["iterations"][0]["levels"][0]["generated_tokens"] = 32768
    (bench / "result_m1.json").write_text(json.dumps(result))
    f = _triage(bench)
    row = f.failures[0]
    assert row.truncated is True
    assert row.reasons == ("truncated",)
    assert row.artefact_candidate is False


def test_truncated_from_protocol_max_tokens(tmp_path: Path) -> None:
    from tests.unit.benchmarks.protocol_factory import write_protocol

    protocol = write_protocol(tmp_path / "protocol.yaml", coding_iterations=15)
    assert resolve_max_tokens(protocol, None) == 32768
    assert resolve_max_tokens(None, 4096) == 4096
    with pytest.raises(ValueError, match="exactly one"):
        resolve_max_tokens(None, None)
    with pytest.raises(ValueError, match="exactly one"):
        resolve_max_tokens(protocol, 4096)


def test_max_tokens_required_for_legacy_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gpumod.benchmarks.coding import failure_triage

    _make_bench(tmp_path)
    out = tmp_path / "triage.json"
    monkeypatch.chdir(tmp_path)
    rc = failure_triage.main(["--bench-dir", "bench", "--write", str(out)])
    assert rc == 2
    captured = capsys.readouterr()
    assert "max-tokens" in captured.err + captured.out


def test_counts_have_every_key(tmp_path: Path) -> None:
    bench = _make_bench(tmp_path)
    f = _triage(bench)
    assert set(f.counts_by_category) == {
        "errored",
        "no_code",
        "syntax_error",
        "import_error",
        "timeout",
        "test_failure",
    }
    assert set(f.counts_by_reason) == {
        "errored",
        "flaky",
        "grader_drift",
        "other_fence_passes",
        "truncated",
    }
    assert f.counts_by_category["test_failure"] == 1
    assert f.artefact_candidates == 0  # single consistent failing regrade


def test_check_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gpumod.benchmarks.coding import failure_triage

    _make_bench(tmp_path)
    out = tmp_path / "triage.json"
    monkeypatch.chdir(tmp_path)
    argv = ["--bench-dir", "bench", "--runs", "2", "--max-tokens", "32768"]
    assert failure_triage.main([*argv, "--write", str(out)]) == 0
    assert failure_triage.main([*argv, "--check", str(out)]) == 0
    out.write_text(out.read_text().replace('"runs":2', '"runs":3'))
    assert failure_triage.main([*argv, "--check", str(out)]) == 1


def test_paths_cwd_relative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gpumod.benchmarks.coding import failure_triage

    _make_bench(tmp_path)
    out = tmp_path / "triage.json"
    monkeypatch.chdir(tmp_path)
    assert (
        failure_triage.main(["--bench-dir", "bench", "--max-tokens", "99", "--write", str(out)])
        == 0
    )
    data = json.loads(out.read_text())
    assert data["bench_dir"] == "bench"
    assert not data["bench_dir"].startswith("/")
