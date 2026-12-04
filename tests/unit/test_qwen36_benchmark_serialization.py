"""Per-level token/timing serialization in the coding runner (gpumod-hs69.3).

``scripts/run_qwen36_benchmark.py`` is a utility script, not part of the
``gpumod`` package, so it is loaded via ``importlib`` (same pattern as
``test_agentworld_benchmark_entry.py``). No server is contacted: the LLM
client and the pytest validator are replaced with in-memory fakes.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from gpumod.benchmarks.coding.levels import ValidationResult
from gpumod.benchmarks.coding.llm_client import usage_reasoning_tokens
from gpumod.benchmarks.coding.result_schema import (
    PERF_LEVEL_KEYS,
    LevelArtifact,
    serialize_level,
)

if TYPE_CHECKING:
    from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "run_qwen36_benchmark.py"
_REPORT_SCRIPT = _REPO_ROOT / "scripts" / "run_benchmarks.py"
_LEGACY_RESULT = (
    _REPO_ROOT
    / "docs"
    / "benchmarks"
    / "20260720_gemma4_26b_a4b_vs_31b_qat"
    / "result_gemma4-26b-a4b-qat-q4.json"
)


def _load(name: str, path: Path) -> ModuleType:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec so @dataclass can resolve annotations via sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


runner = _load("run_qwen36_benchmark", _SCRIPT)


class _FakeClient:
    """Stand-in for LlamaCppClient exposing only what the runner reads."""

    def __init__(
        self,
        *,
        last_timing: dict[str, Any] | None = None,
        last_usage: dict[str, Any] | None = None,
        reasoning: str = "",
        tokenize_count: int | None = None,
        generate_error: Exception | None = None,
        response: str = "```python\npass\n```",
    ) -> None:
        self.last_timing = last_timing
        self.last_usage = last_usage
        # Mirrors LlamaCppClient.last_reasoning_tokens (gpumod-hs69.6).
        self.last_reasoning_tokens = usage_reasoning_tokens(last_usage)
        self.last_reasoning_content = reasoning
        self.count_tokens = AsyncMock(return_value=tokenize_count)
        self._generate_error = generate_error
        self._response = response

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        if self._generate_error is not None:
            raise self._generate_error
        return self._response

    async def close(self) -> None:
        return None


class _FakeValidator:
    def validate(self, code: str, test_code: str) -> ValidationResult:
        return ValidationResult(
            passed=False, pass_rate=0.0, tests_passed=0, tests_total=1, error="fake"
        )


class _RecordingValidator(_FakeValidator):
    """Records every code string handed to validate()."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def validate(self, code: str, test_code: str) -> ValidationResult:
        self.seen.append(code)
        return super().validate(code, test_code)


_TIMING: dict[str, Any] = {
    "prompt_tokens": 120,
    "cached_tokens": 30,
    "generated_tokens": 900,
    "prompt_ms": 80.5,
    "generation_ms": 9000.0,
    "draft_n": 600,
    "draft_n_accepted": 480,
}


# ---------------------------------------------------------------------------
# reasoning_tokens resolution order: usage details -> /tokenize -> None
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reasoning_tokens_from_usage_details() -> None:
    client = _FakeClient(
        last_timing=_TIMING,
        last_usage={"completion_tokens_details": {"reasoning_tokens": 700}},
        reasoning="thinking...",
        tokenize_count=999,
    )

    fields = await runner._level_perf_fields(client, errored=False)

    assert fields["reasoning_tokens"] == 700
    client.count_tokens.assert_not_awaited()
    # Timing fields are copied through verbatim.
    for key, value in _TIMING.items():
        assert fields[key] == value


@pytest.mark.asyncio
async def test_reasoning_tokens_falls_back_to_tokenize() -> None:
    # llama-server never reports reasoning_tokens in usage.
    client = _FakeClient(
        last_timing=_TIMING,
        last_usage={"prompt_tokens": 120, "completion_tokens": 900},
        reasoning="thinking...",
        tokenize_count=650,
    )

    fields = await runner._level_perf_fields(client, errored=False)

    assert fields["reasoning_tokens"] == 650
    client.count_tokens.assert_awaited_once_with("thinking...")


@pytest.mark.asyncio
async def test_reasoning_tokens_none_without_reasoning() -> None:
    client = _FakeClient(last_timing=_TIMING, last_usage=None, reasoning="", tokenize_count=5)

    fields = await runner._level_perf_fields(client, errored=False)

    assert fields["reasoning_tokens"] is None
    client.count_tokens.assert_not_awaited()


# ---------------------------------------------------------------------------
# Error path: stale timing from a previous level must not leak
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_error_level_has_null_token_fields() -> None:
    # The fake keeps STALE timing/usage/reasoning around while generate()
    # raises: the runner must not record them against the errored level.
    client = _FakeClient(
        last_timing=_TIMING,
        last_usage={"completion_tokens_details": {"reasoning_tokens": 700}},
        reasoning="stale",
        tokenize_count=650,
        generate_error=RuntimeError("server died"),
    )
    model = next(iter(runner.REGISTRY.values()))
    bench = runner.ArchitectureBenchmark(model=model, iterations=1)
    bench.client = client
    bench.validator = _FakeValidator()

    result = await bench._run_iteration(1)

    assert result.levels
    for lv in result.levels:
        out = serialize_level(lv)
        for key in PERF_LEVEL_KEYS:
            assert out[key] is None, f"L{lv.level} {key} leaked stale value"
    client.count_tokens.assert_not_awaited()


@pytest.mark.asyncio
async def test_errored_level_contributes_no_tps_sample() -> None:
    # Review fix: an errored level used to record a fabricated
    # len("ERROR...")//4 token count, injecting a near-0 t/s sample into
    # mean_tps -> summary.tps.mean -> load_coding's tps.
    client = _FakeClient(generate_error=RuntimeError("server died"))
    model = next(iter(runner.REGISTRY.values()))
    bench = runner.ArchitectureBenchmark(model=model, iterations=1)
    bench.client = client
    bench.validator = _FakeValidator()

    result = await bench._run_iteration(1)

    assert "mean_tps" not in result.metrics


@pytest.mark.asyncio
async def test_successful_level_records_perf_fields() -> None:
    client = _FakeClient(last_timing=_TIMING, reasoning="r", tokenize_count=3)
    model = next(iter(runner.REGISTRY.values()))
    bench = runner.ArchitectureBenchmark(model=model, iterations=1)
    bench.client = client
    bench.validator = _FakeValidator()

    result = await bench._run_iteration(1)

    lv = result.levels[0]
    assert lv.generated_tokens == 900
    assert lv.cached_tokens == 30
    assert lv.draft_n_accepted == 480
    assert lv.reasoning_tokens == 3


# ---------------------------------------------------------------------------
# summary.json and result_<model>.json share one level serializer
# ---------------------------------------------------------------------------


def _run_with_one_level(tmp_path: Path) -> Any:
    lv = LevelArtifact(
        level=1,
        name="FizzBuzz",
        points_possible=10,
        prompt="p",
        response="```python\npass\n```",
        validation={
            "passed": True,
            "pass_rate": 1.0,
            "tests_passed": 1,
            "tests_total": 1,
            "error": None,
        },
        points_earned=10,
        duration_seconds=1.5,
        timestamp="2026-12-03T00:00:00+00:00",
        prompt_tokens=10,
        cached_tokens=0,
        generated_tokens=20,
        prompt_ms=5.0,
        generation_ms=100.0,
        draft_n=None,
        draft_n_accepted=None,
        reasoning_tokens=12,
    )
    it = runner.IterationResult(
        iteration=1,
        levels=[lv],
        total_score=10,
        levels_passed=1,
        metrics={},
        timestamp="2026-12-03T00:00:01+00:00",
    )
    model = next(iter(runner.REGISTRY.values()))
    return runner.BenchmarkRun(
        model=model,
        config={},
        iterations=[it],
        summary={
            "scores": [10],
            "stats": {"mean": 10.0, "std": 0.0, "min": 10, "max": 10},
            "confidence_interval": {"lower": 10.0, "upper": 10.0},
            "tps": {"mean": None, "values": []},
            "vram_peak_mb": None,
        },
        started_at="s",
        completed_at="c",
    )


def test_summary_json_and_result_json_share_level_serializer(tmp_path: Path) -> None:
    run = _run_with_one_level(tmp_path)
    bench = runner.ArchitectureBenchmark(model=run.model, iterations=1, output_dir=tmp_path)

    bench._save_artifacts(run)

    expected = [serialize_level(lv) for lv in run.iterations[0].levels]
    result = json.loads((tmp_path / f"result_{run.model.id}.json").read_text())
    summary = json.loads(
        (tmp_path / "artifacts" / run.model.id / "iter_01" / "summary.json").read_text()
    )
    assert result["iterations"][0]["levels"] == expected
    assert summary["levels"] == expected


# ---------------------------------------------------------------------------
# Backward compatibility with the report loader
# ---------------------------------------------------------------------------


def test_legacy_20260720_result_still_loads_through_load_coding() -> None:
    report = _load("_run_benchmarks_hs69_3", _REPORT_SCRIPT)
    assert _LEGACY_RESULT.exists()

    key, coding, meta, _ = report.load_coding(_LEGACY_RESULT)

    assert key == "gemma4-26b-a4b-qat-q4"
    assert coding["iterations"] == 15
    assert set(coding["per_level"]) == {"L1", "L2", "L3", "L4", "L5"}
    assert coding["mean"] is not None
    assert meta["architecture"]


def test_new_result_json_loads_through_load_coding(tmp_path: Path) -> None:
    report = _load("_run_benchmarks_hs69_3", _REPORT_SCRIPT)
    run = _run_with_one_level(tmp_path)
    bench = runner.ArchitectureBenchmark(model=run.model, iterations=1, output_dir=tmp_path)
    bench._save_artifacts(run)

    key, coding, _, _ = report.load_coding(tmp_path / f"result_{run.model.id}.json")

    assert key == run.model.id
    assert coding["per_level"] == {"L1": 1}


# ---------------------------------------------------------------------------
# gpumod-hs69.33: one extraction path -- L*_code.py is what the validator saw
# ---------------------------------------------------------------------------

_UNFENCED_CODE = "def fizzbuzz(n):\n    return str(n)"


@pytest.mark.asyncio
async def test_saved_code_file_equals_validated_code(tmp_path: Path) -> None:
    client = _FakeClient(
        last_timing=_TIMING,
        reasoning="draft first:\n```python\ndraft = 0\n```",
        tokenize_count=3,
        response=_UNFENCED_CODE,
    )
    validator = _RecordingValidator()
    model = next(iter(runner.REGISTRY.values()))
    bench = runner.ArchitectureBenchmark(model=model, iterations=1, output_dir=tmp_path)
    bench.client = client
    bench.validator = validator

    iteration = await bench._run_iteration(1)
    run = runner.BenchmarkRun(
        model=model,
        config={},
        iterations=[iteration],
        summary={},
        started_at="s",
        completed_at="c",
    )
    bench._save_artifacts(run)

    iter_dir = tmp_path / "artifacts" / model.id / "iter_01"
    assert validator.seen
    for lv, validated in zip(iteration.levels, validator.seen, strict=True):
        saved = (iter_dir / f"L{lv.level}_code.py").read_text()
        assert saved == validated == _UNFENCED_CODE


@pytest.mark.asyncio
async def test_saved_code_file_equals_validated_reasoning_fence(tmp_path: Path) -> None:
    # Prose content + fenced code in reasoning: the validator scores the
    # reasoning fence. A re-extraction from the wrapped artifact response
    # would unwrap to <content> ("I could not finish.") and save prose, so
    # this case pins the single extraction path.
    client = _FakeClient(
        last_timing=_TIMING,
        reasoning="plan:\n```python\nanswer = 42\n```",
        tokenize_count=3,
        response="I could not finish.",
    )
    validator = _RecordingValidator()
    model = next(iter(runner.REGISTRY.values()))
    bench = runner.ArchitectureBenchmark(model=model, iterations=1, output_dir=tmp_path)
    bench.client = client
    bench.validator = validator

    iteration = await bench._run_iteration(1)
    run = runner.BenchmarkRun(
        model=model,
        config={},
        iterations=[iteration],
        summary={},
        started_at="s",
        completed_at="c",
    )
    bench._save_artifacts(run)

    iter_dir = tmp_path / "artifacts" / model.id / "iter_01"
    assert validator.seen
    for lv, validated in zip(iteration.levels, validator.seen, strict=True):
        saved = (iter_dir / f"L{lv.level}_code.py").read_text()
        assert saved == validated == "answer = 42"


def test_level_artifact_code_not_serialized(tmp_path: Path) -> None:
    run = _run_with_one_level(tmp_path)
    lv = dataclasses.replace(run.iterations[0].levels[0], code="x = 1")

    assert "code" not in serialize_level(lv)


def test_runner_no_longer_parses_usage_itself() -> None:
    # gpumod-hs69.6: usage parsing lives in LlamaCppClient (shared with
    # the AgentWorld runner), not in the coding script.
    assert not hasattr(runner, "_usage_reasoning_tokens")
