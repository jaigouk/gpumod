"""Re-score coding results from saved artifacts (gpumod-hs69.34).

``scripts/rescore_coding_artifacts.py`` is a utility script, loaded via
``importlib`` like ``test_qwen36_benchmark_serialization.py``. pytest is never
executed: the validator is an in-memory fake that passes iff the code parses.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from gpumod.benchmarks.coding.levels import ValidationResult

if TYPE_CHECKING:
    from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "rescore_coding_artifacts.py"


def _load(name: str, path: Path) -> ModuleType:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rescore = _load("rescore_coding_artifacts", _SCRIPT)

_MODEL_ID = "fake-coder"  # not in REGISTRY -> CodeAnswerNormalizer default
_UNFENCED = "def solve():\n    return 1"
_L1_RESPONSE = (
    "<reasoning_content>\nthink first\n```python\ndraft = (\n```\n</reasoning_content>\n\n"
    f"<content>\n{_UNFENCED}\n</content>"
)
_L2_RESPONSE = "ERROR: server died"
_L3_RESPONSE = "```python\nx = 1\n```"


class _ParsesValidator:
    """Passes iff the code is non-empty and parses as Python."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def validate(self, code: str, test_code: str) -> ValidationResult:
        self.seen.append(code)
        try:
            ast.parse(code)
            ok = bool(code)
        except SyntaxError:
            ok = False
        return ValidationResult(
            passed=ok,
            pass_rate=1.0 if ok else 0.0,
            tests_passed=3 if ok else 0,
            tests_total=3,
            error=None if ok else "SyntaxError in generated code",
        )


def _level(n: int, *, passed: bool, points: int) -> dict[str, Any]:
    return {
        "level": n,
        "name": f"L{n}",
        "points_possible": points,
        "points_earned": points if passed else 0,
        "validation": {
            "passed": passed,
            "pass_rate": 1.0 if passed else 0.0,
            "tests_passed": 3 if passed else 0,
            "tests_total": 3 if passed else 0,
            "error": None if passed else "SyntaxError in generated code",
        },
        "duration_seconds": 12.5,
        "timestamp": "2026-12-03T00:00:00+00:00",
        "prompt_tokens": 100 + n,
        "cached_tokens": 0,
        "generated_tokens": 900 + n,
        "prompt_ms": 50.0,
        "generation_ms": 9000.0,
        "draft_n": 10,
        "draft_n_accepted": 7,
        "reasoning_tokens": 700,
    }


def _build_tree(root: Path) -> Path:
    """A bench dir with one coding result (1 iteration, L1..L3) + noise files."""
    levels = [
        _level(1, passed=False, points=25),  # unfenced content -> flips to pass
        _level(2, passed=False, points=25),  # errored -> stays 0
        _level(3, passed=True, points=20),  # fenced -> stays pass
    ]
    iteration = {
        "iteration": 1,
        "total_score": 20,
        "levels_passed": 1,
        "metrics": {"mean_tps": 70.0, "vram_idle_mb": 22000},
        "timestamp": "2026-12-03T00:01:00+00:00",
        "levels": levels,
    }
    result = {
        "model": {"id": _MODEL_ID, "name": "Fake"},
        "config": {"iterations": 1},
        "iterations": [iteration],
        "summary": {
            "scores": [20],
            "stats": {"mean": 20.0, "std": 0.0, "min": 20, "max": 20},
            "confidence_interval": {"lower": 20.0, "upper": 20.0},
            "tps": {"mean": 70.0, "values": [70.0]},
            "vram_peak_mb": 23000,
        },
        "started_at": "s",
        "completed_at": "c",
    }
    (root / f"result_{_MODEL_ID}.json").write_text(json.dumps(result, indent=2))
    (root / f"result_agentworld_{_MODEL_ID}.json").write_text(
        json.dumps({"model_name": _MODEL_ID, "summary": {}, "records": []}, indent=2)
    )
    smoke = root / "smoke"
    smoke.mkdir()
    (smoke / "rung.jsonl").write_text('{"x": 1}\n')

    iter_dir = root / "artifacts" / _MODEL_ID / "iter_01"
    iter_dir.mkdir(parents=True)
    for n, resp in ((1, _L1_RESPONSE), (2, _L2_RESPONSE), (3, _L3_RESPONSE)):
        (iter_dir / f"L{n}_response.txt").write_text(resp)
        (iter_dir / f"L{n}_code.py").write_text("stale")
    summary = {k: v for k, v in iteration.items() if k != "levels"} | {"levels": levels}
    (iter_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return root


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _result(root: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((root / f"result_{_MODEL_ID}.json").read_text())
    return data


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    return _build_tree(tmp_path)


def test_rescore_flips_unfenced_python_level_to_pass(tree: Path) -> None:
    rescore.rescore_bench_dir(tree, ticket="gpumod-test", validator=_ParsesValidator())

    l1 = _result(tree)["iterations"][0]["levels"][0]
    assert l1["validation"]["passed"] is True
    assert l1["validation"]["error"] is None
    assert l1["points_earned"] == 25


def test_rescore_keeps_errored_level_at_zero(tree: Path) -> None:
    before = _result(tree)["iterations"][0]["levels"][1]
    validator = _ParsesValidator()

    rescore.rescore_bench_dir(tree, ticket="gpumod-test", validator=validator)

    l2 = _result(tree)["iterations"][0]["levels"][1]
    assert l2 == before
    assert l2["points_earned"] == 0
    assert len(validator.seen) == 2  # L1 + L3 only; the errored level is skipped
    assert (tree / "artifacts" / _MODEL_ID / "iter_01" / "L2_code.py").read_text() == "stale"


def test_rescore_recomputes_iteration_and_summary_stats_only(tree: Path) -> None:
    before = _result(tree)

    rescore.rescore_bench_dir(tree, ticket="gpumod-test", validator=_ParsesValidator())

    after = _result(tree)
    it = after["iterations"][0]
    assert it["total_score"] == 45
    assert it["levels_passed"] == 2
    assert after["summary"]["scores"] == [45]
    assert after["summary"]["stats"]["mean"] == 45.0
    assert after["summary"]["confidence_interval"] == {"lower": 45.0, "upper": 45.0}
    # Untouched: perf, metrics, tps, vram, metadata.
    assert after["summary"]["tps"] == before["summary"]["tps"]
    assert after["summary"]["vram_peak_mb"] == before["summary"]["vram_peak_mb"]
    assert it["metrics"] == before["iterations"][0]["metrics"]
    assert it["timestamp"] == before["iterations"][0]["timestamp"]
    for key in ("model", "config", "started_at", "completed_at"):
        assert after[key] == before[key]
    for old, new in zip(before["iterations"][0]["levels"], it["levels"], strict=True):
        for key in old:
            if key not in ("validation", "points_earned"):
                assert new[key] == old[key], key


def test_rescore_writes_code_file_and_summary_json(tree: Path) -> None:
    validator = _ParsesValidator()

    rescore.rescore_bench_dir(tree, ticket="gpumod-test", validator=validator)

    iter_dir = tree / "artifacts" / _MODEL_ID / "iter_01"
    assert (iter_dir / "L1_code.py").read_text() == _UNFENCED == validator.seen[0]
    assert (iter_dir / "L3_code.py").read_text() == "x = 1"
    summary = json.loads((iter_dir / "summary.json").read_text())
    it = _result(tree)["iterations"][0]
    assert summary["levels"] == it["levels"]
    assert summary["total_score"] == 45
    assert summary["levels_passed"] == 2
    assert summary["metrics"] == it["metrics"]


def test_rescore_records_previous_scores_and_flips(tree: Path) -> None:
    outcomes = rescore.rescore_bench_dir(tree, ticket="gpumod-test", validator=_ParsesValidator())

    block = _result(tree)["rescore"]
    assert block["tool"] == "rescore_coding_artifacts.py"
    assert block["rescored_at"]
    assert block["previous_scores"] == [20]
    assert block["flips"] == {"fail_to_pass": 1, "pass_to_fail": 0}
    assert [o.model_id for o in outcomes] == [_MODEL_ID]
    assert outcomes[0].fail_to_pass == 1
    assert outcomes[0].pass_to_fail == 0


def test_rescore_records_given_ticket(tree: Path) -> None:
    rescore.rescore_bench_dir(tree, validator=_ParsesValidator(), ticket="gpumod-a7v7")

    assert _result(tree)["rescore"]["ticket"] == "gpumod-a7v7"


def test_main_requires_ticket(tree: Path) -> None:
    before = _snapshot(tree)

    with pytest.raises(SystemExit):
        rescore.main([str(tree)])
    assert _snapshot(tree) == before


def test_main_rejects_malformed_ticket(tree: Path) -> None:
    before = _snapshot(tree)

    with pytest.raises(SystemExit):
        rescore.main([str(tree), "--ticket", "hs69"])
    assert _snapshot(tree) == before


def test_main_writes_ticket(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rescore, "PytestValidator", _ParsesValidator)

    assert rescore.main([str(tree), "--ticket", "gpumod-x1.2"]) == 0
    assert _result(tree)["rescore"]["ticket"] == "gpumod-x1.2"


def test_dry_run_writes_nothing(tree: Path) -> None:
    before = _snapshot(tree)

    outcomes = rescore.rescore_bench_dir(
        tree, ticket="gpumod-test", validator=_ParsesValidator(), dry_run=True
    )

    assert _snapshot(tree) == before
    assert outcomes[0].old_scores == [20]
    assert outcomes[0].new_scores == [45]


def test_skips_agentworld_results(tree: Path) -> None:
    aw = tree / f"result_agentworld_{_MODEL_ID}.json"
    before = aw.read_bytes()

    outcomes = rescore.rescore_bench_dir(tree, ticket="gpumod-test", validator=_ParsesValidator())

    assert aw.read_bytes() == before
    assert [o.model_id for o in outcomes] == [_MODEL_ID]


def test_rescore_creates_no_new_files(tree: Path) -> None:
    before = set(_snapshot(tree))

    rescore.rescore_bench_dir(tree, ticket="gpumod-test", validator=_ParsesValidator())

    assert set(_snapshot(tree)) == before
    assert (tree / "smoke" / "rung.jsonl").read_text() == '{"x": 1}\n'


def test_model_filter_limits_rescore(tree: Path) -> None:
    before = _snapshot(tree)

    outcomes = rescore.rescore_bench_dir(
        tree, ticket="gpumod-test", validator=_ParsesValidator(), models=["some-other-model"]
    )

    assert outcomes == []
    assert _snapshot(tree) == before


def test_already_rescored_result_is_skipped(tree: Path) -> None:
    rescore.rescore_bench_dir(tree, ticket="gpumod-test", validator=_ParsesValidator())
    after_first = _snapshot(tree)

    outcomes = rescore.rescore_bench_dir(tree, ticket="gpumod-test", validator=_ParsesValidator())

    assert outcomes == []
    assert _snapshot(tree) == after_first


def test_missing_response_file_raises_clear_error(tree: Path) -> None:
    (tree / "artifacts" / _MODEL_ID / "iter_01" / "L1_response.txt").unlink()
    before = _snapshot(tree)

    with pytest.raises(rescore.RescoreError, match=r"L1_response\.txt"):
        rescore.rescore_bench_dir(tree, ticket="gpumod-test", validator=_ParsesValidator())
    assert _snapshot(tree) == before  # nothing half-written


def test_rescore_uses_grading_module() -> None:
    # gpumod-n40t.3: the local grade_response copy is gone; grading comes from
    # gpumod.benchmarks.coding.grading (one grading path for runner + rescore).

    src = _SCRIPT.read_text()
    assert "def grade_response" not in src
    assert "from gpumod.benchmarks.coding.grading import" in src
    assert "grade_artifact(" in src
    # And the loaded module exposes the grading path (not TYPE_CHECKING-only).
    assert hasattr(rescore, "grade_artifact")
    assert hasattr(rescore, "normalizer_for")


def test_rescore_block_records_grader_version() -> None:
    # The rescore block stamps which grader produced the new grades.
    src = _SCRIPT.read_text()
    assert '"grader_version": GRADER_VERSION' in src
