"""qwen35 provider-comparison runner on the shared level schema (gpumod-hs69.13).

``scripts/run_qwen35_benchmark.py`` kept a private ``LevelArtifact`` and two
hand-written level dicts (result JSON and per-iteration ``summary.json``).
These tests pin that the committed qwen35 result JSONs still load through
``scripts/run_benchmarks.py:load_coding`` and that every serialized level is a
superset of the old keys, then require both writers to go through
``gpumod.benchmarks.coding.result_schema.serialize_level``.

Scripts are not package modules, so they are loaded via ``importlib``. No
server is contacted.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from gpumod.benchmarks.coding import result_schema
from gpumod.benchmarks.coding.result_schema import LEGACY_LEVEL_KEYS, serialize_level

if TYPE_CHECKING:
    from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "run_qwen35_benchmark.py"
_REPORT_SCRIPT = _REPO_ROOT / "scripts" / "run_benchmarks.py"
_RESULT_DIR = _REPO_ROOT / "docs" / "benchmarks" / "20260226_qwen35_35b_a3b_provider_comparison"
_RESULTS = sorted(_RESULT_DIR.glob("result_*.json"))
# Keys the pre-migration per-iteration summary.json carried for each level.
_OLD_SUMMARY_LEVEL_KEYS = {"level", "name", "points_earned", "validation", "duration_seconds"}


def _load(name: str, path: Path) -> ModuleType:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # lets @dataclass resolve annotations
    spec.loader.exec_module(module)
    return module


qwen35 = _load("run_qwen35_benchmark", _SCRIPT)
report = _load("run_benchmarks_for_qwen35", _REPORT_SCRIPT)


def _artifact(level: int = 1) -> Any:
    return qwen35.LevelArtifact(
        level=level,
        name=f"level-{level}",
        points_possible=20,
        prompt="prompt",
        response="```python\nprint('hi')\n```",
        validation={"passed": True},
        points_earned=20,
        duration_seconds=1.5,
        timestamp="2026-12-03T00:00:00+00:00",
    )


def _run() -> Any:
    iteration = qwen35.IterationResult(
        iteration=1,
        levels=[_artifact(1), _artifact(2)],
        total_score=40,
        levels_passed=2,
        metrics={"vram_idle_mb": 20000},
        timestamp="2026-12-03T00:00:00+00:00",
    )
    return qwen35.BenchmarkRun(
        provider=qwen35.PROVIDERS["aessedai"],
        config={"iterations": 1},
        iterations=[iteration],
        summary={},
        started_at="2026-12-03T00:00:00+00:00",
        completed_at="2026-12-03T00:01:00+00:00",
    )


class TestCharacterization:
    """Green before and after the migration."""

    def test_committed_results_exist(self) -> None:
        assert len(_RESULTS) == 3

    @pytest.mark.parametrize("path", _RESULTS, ids=lambda p: p.stem)
    def test_committed_results_load_via_load_coding(self, path: Path) -> None:
        key, coding, _meta, _gguf = report.load_coding(path)
        assert key == path.stem  # qwen35 JSONs carry "provider", not "model"
        assert coding["iterations"] > 0
        assert set(coding["per_level"]) <= {"L1", "L2", "L3", "L4", "L5"}
        assert coding["mean"] is not None

    @pytest.mark.parametrize("path", _RESULTS, ids=lambda p: p.stem)
    def test_committed_level_keys_are_legacy_keys(self, path: Path) -> None:
        data = json.loads(path.read_text())
        for it in data["iterations"]:
            for lv in it["levels"]:
                assert set(lv) == set(LEGACY_LEVEL_KEYS)

    def test_result_level_keys_superset_of_old(self) -> None:
        data = qwen35.Qwen35Benchmark(qwen35.PROVIDERS["aessedai"])._serialize_run(_run())
        for lv in data["iterations"][0]["levels"]:
            assert set(lv) >= set(LEGACY_LEVEL_KEYS)
            assert "response" not in lv
            assert "prompt" not in lv

    def test_summary_level_keys_superset_of_old(self, tmp_path: Path) -> None:
        bench = qwen35.Qwen35Benchmark(qwen35.PROVIDERS["aessedai"], output_dir=tmp_path)
        bench._save_artifacts(_run())
        summary = json.loads(
            (tmp_path / "artifacts" / "aessedai" / "iter_01" / "summary.json").read_text()
        )
        for lv in summary["levels"]:
            assert set(lv) >= _OLD_SUMMARY_LEVEL_KEYS

    def test_new_result_still_loads_via_load_coding(self, tmp_path: Path) -> None:
        bench = qwen35.Qwen35Benchmark(qwen35.PROVIDERS["aessedai"], output_dir=tmp_path)
        bench._save_artifacts(_run())
        _key, coding, _meta, _gguf = report.load_coding(tmp_path / "result_aessedai.json")
        assert coding["per_level"] == {"L1": 1, "L2": 1}


class TestSharedSchema:
    """RED before the migration: the script must use result_schema."""

    def test_uses_shared_level_artifact(self) -> None:
        assert qwen35.LevelArtifact is result_schema.LevelArtifact

    def test_result_levels_go_through_serialize_level(self) -> None:
        run = _run()
        data = qwen35.Qwen35Benchmark(qwen35.PROVIDERS["aessedai"])._serialize_run(run)
        assert data["iterations"][0]["levels"] == [
            serialize_level(lv) for lv in run.iterations[0].levels
        ]

    def test_summary_levels_go_through_serialize_level(self, tmp_path: Path) -> None:
        run = _run()
        bench = qwen35.Qwen35Benchmark(qwen35.PROVIDERS["aessedai"], output_dir=tmp_path)
        bench._save_artifacts(run)
        summary = json.loads(
            (tmp_path / "artifacts" / "aessedai" / "iter_01" / "summary.json").read_text()
        )
        assert summary["levels"] == [serialize_level(lv) for lv in run.iterations[0].levels]
