"""Tests for Qwen3.5 benchmark runner."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from gpumod.benchmarks.coding.runner import (
    DEFAULT_CONTEXT_SIZE,
    DEFAULT_ITERATIONS,
    BenchmarkConfig,
    BenchmarkRunner,
)
from gpumod.benchmarks.coding.sampler_config import THINKING_CODING


class TestBenchmarkConfig:
    """Test benchmark configuration."""

    def test_default_iterations(self) -> None:
        assert DEFAULT_ITERATIONS == 15

    def test_default_context_size(self) -> None:
        assert DEFAULT_CONTEXT_SIZE == 32768

    def test_config_defaults(self) -> None:
        config = BenchmarkConfig(model_id="test-model")
        assert config.iterations == DEFAULT_ITERATIONS
        assert config.context_size == DEFAULT_CONTEXT_SIZE
        assert config.sampler == THINKING_CODING

    def test_config_custom_values(self) -> None:
        config = BenchmarkConfig(
            model_id="test-model",
            iterations=10,
            context_size=65536,
        )
        assert config.iterations == 10
        assert config.context_size == 65536


class TestBenchmarkRunner:
    """Test benchmark runner."""

    def test_runner_creation(self) -> None:
        config = BenchmarkConfig(model_id="test-model")
        runner = BenchmarkRunner(config)
        assert runner.config == config

    def test_runner_has_levels(self) -> None:
        config = BenchmarkConfig(model_id="test-model")
        runner = BenchmarkRunner(config)
        assert len(runner.levels) >= 5  # At least 5 levels

    @pytest.mark.asyncio
    async def test_run_single_iteration(self) -> None:
        """Test running a single iteration with mock LLM."""
        config = BenchmarkConfig(model_id="test-model", iterations=1)
        runner = BenchmarkRunner(config)

        # Mock the LLM client
        mock_client = AsyncMock()
        mock_client.generate.return_value = "def add_job(self, job): pass"
        runner.set_client(mock_client)

        results = await runner.run()
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_run_multiple_iterations(self) -> None:
        """Test running multiple iterations."""
        config = BenchmarkConfig(model_id="test-model", iterations=3)
        runner = BenchmarkRunner(config)

        mock_client = AsyncMock()
        mock_client.generate.return_value = "def add_job(self, job): pass"
        runner.set_client(mock_client)

        results = await runner.run()
        assert len(results) == 3

    @pytest.mark.asyncio
    async def test_run_collects_scores(self) -> None:
        """Test that run collects scores from all iterations."""
        config = BenchmarkConfig(model_id="test-model", iterations=5)
        runner = BenchmarkRunner(config)

        mock_client = AsyncMock()
        mock_client.generate.return_value = "def add_job(self, job): pass"
        runner.set_client(mock_client)

        results = await runner.run()
        scores = [r.total_score for r in results]
        assert len(scores) == 5


class TestBenchmarkRunnerReport:
    """Test benchmark report generation."""

    @pytest.mark.asyncio
    async def test_generate_report(self) -> None:
        config = BenchmarkConfig(model_id="test-model", iterations=3)
        runner = BenchmarkRunner(config)

        mock_client = AsyncMock()
        mock_client.generate.return_value = "def add_job(self, job): pass"
        runner.set_client(mock_client)

        await runner.run()
        report = runner.generate_report()

        assert "model_id" in report
        assert report["model_id"] == "test-model"
        assert "stats" in report
        assert "mean" in report["stats"]
        assert "std" in report["stats"]
        assert "confidence_interval" in report


# ---------------------------------------------------------------------------
# --protocol/--arm in the CLI runner (gpumod-n40t.1)
# ---------------------------------------------------------------------------
#
# scripts/run_qwen36_benchmark.py is a utility script, loaded via importlib
# (same pattern as tests/unit/test_qwen36_benchmark_serialization.py).

import importlib.util  # noqa: E402
import json  # noqa: E402
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from typing import TYPE_CHECKING, Any  # noqa: E402

import pytest  # noqa: E402

from gpumod.benchmarks.coding.grading import GRADER_VERSION  # noqa: E402
from gpumod.benchmarks.coding.result_schema import serialize_level  # noqa: E402
from gpumod.benchmarks.protocol import ArmProtocol, stamp  # noqa: E402
from tests.unit.benchmarks.protocol_factory import make_protocol, write_protocol  # noqa: E402

if TYPE_CHECKING:
    from types import ModuleType

_SCRIPT = _Path(__file__).resolve().parents[4] / "scripts" / "run_qwen36_benchmark.py"


def _load_cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_qwen36_benchmark_cli", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    _sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cli = _load_cli()

_CLI_ARGS = ["run_qwen36_benchmark.py", "--base-url", "http://localhost:8080"]


def _parse(monkeypatch: pytest.MonkeyPatch, *extra: str, out: str = "out") -> tuple[Any, Any]:
    argv = [*_CLI_ARGS, "--output-dir", out, *extra]
    monkeypatch.setattr(_sys, "argv", argv)
    parser = cli._build_parser()
    return cli.parse_args(), parser


def _resolve(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: _Path,
    *extra: str,
    out: str = "out",
    **protocol_overrides: Any,
) -> Any:
    path = write_protocol(tmp_path / "protocol.yaml", **protocol_overrides)
    args, parser = _parse(monkeypatch, "--protocol", str(path), "--arm", "qwen36-27b", *extra)
    return cli._resolve_protocol(args, parser), args


class TestRunnerProtocol:
    """--protocol/--arm derives the run and refuses conflicts."""

    def test_protocol_sets_iterations_and_max_tokens(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: _Path
    ) -> None:
        (resolved, args) = _resolve(monkeypatch, tmp_path, coding_iterations=7, out=str(tmp_path))
        assert resolved is not None
        assert args.iterations == 7
        assert args.max_tokens == 32768
        assert args.model == "qwen36-27b"

    def test_protocol_conflicting_iterations_exits_2(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: _Path
    ) -> None:
        with pytest.raises(SystemExit) as excinfo:
            _resolve(monkeypatch, tmp_path, "--iterations", "10")
        assert excinfo.value.code == 2

    def test_protocol_conflicting_max_tokens_exits_2(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: _Path
    ) -> None:
        with pytest.raises(SystemExit) as excinfo:
            _resolve(monkeypatch, tmp_path, "--max-tokens", "1024")
        assert excinfo.value.code == 2

    def test_protocol_sampler_mismatch_with_registry_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: _Path
    ) -> None:
        strata = ArmProtocol(
            id="qwen4-35b-a3b-strata-bal", engine="strata", sampler="qwen4_thinking"
        )
        mismatched = ArmProtocol(id="qwen36-27b", engine="llamacpp", sampler="non_thinking")
        with pytest.raises(SystemExit) as excinfo:
            _resolve(monkeypatch, tmp_path, arms=(mismatched, strata), out=str(tmp_path))
        assert excinfo.value.code == 2

    def test_protocol_grader_version_mismatch_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: _Path
    ) -> None:
        with pytest.raises(SystemExit) as excinfo:
            _resolve(monkeypatch, tmp_path, grader_version="other-rule", out=str(tmp_path))
        assert excinfo.value.code == 2

    def test_protocol_unknown_arm_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: _Path
    ) -> None:
        path = write_protocol(tmp_path / "protocol.yaml")
        args, parser = _parse(monkeypatch, "--protocol", str(path), "--arm", "gemma4-e4b")
        with pytest.raises(SystemExit) as excinfo:
            cli._resolve_protocol(args, parser)
        assert excinfo.value.code == 2


class _FakeClient:
    """Stand-in for LlamaCppClient exposing only what the runner reads."""

    def __init__(self, response: str = "```python\ndef add_job(self, job): pass\n```") -> None:
        self.last_timing = None
        self.last_reasoning_content = ""
        self.last_reasoning_tokens = None
        self.count_tokens = AsyncMock(return_value=None)
        self._response = response

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        return self._response

    async def close(self) -> None:
        return None


class _PassingValidator:
    def validate(self, code: str, test_code: str) -> Any:
        from gpumod.benchmarks.coding.levels import ValidationResult

        return ValidationResult(
            passed=True, pass_rate=1.0, tests_passed=1, tests_total=1, error=None
        )


async def _one_iteration(tmp_path: _Path, *, protocol_stamp: dict[str, str] | None = None) -> Any:
    model = cli.REGISTRY["qwen36-27b"]
    bench = cli.ArchitectureBenchmark(
        model=model,
        iterations=1,
        output_dir=tmp_path,
        protocol_stamp=protocol_stamp,
    )
    # run() constructs its own client, so patch the class instead of the
    # instance; the validator is injected directly.
    bench.validator = _PassingValidator()
    with patch.object(cli, "LlamaCppClient", return_value=_FakeClient()):
        return await bench.run()


class TestRunnerProtocolStampAndGrading:
    """Result-JSON stamping and the single grading path (R3a)."""

    @pytest.mark.asyncio
    async def test_protocol_result_json_carries_stamp(self, tmp_path: _Path) -> None:
        protocol = make_protocol()
        st = stamp(protocol, _Path("protocol.yaml"), "qwen36-27b")
        await _one_iteration(tmp_path, protocol_stamp=st)
        data = json.loads((tmp_path / "result_qwen36-27b.json").read_text())
        assert data["protocol"] == st

    @pytest.mark.asyncio
    async def test_no_protocol_result_has_no_protocol_key(self, tmp_path: _Path) -> None:
        await _one_iteration(tmp_path)
        data = json.loads((tmp_path / "result_qwen36-27b.json").read_text())
        assert "protocol" not in data

    @pytest.mark.asyncio
    async def test_runner_grades_via_grading_module(self, tmp_path: _Path) -> None:
        # Step 5: the artifact's grade provenance comes from grading.grade_level;
        # no inline extract_code call remains in the CLI runner.
        run = await _one_iteration(tmp_path)
        lv = run.iterations[0].levels[0]
        assert lv.grade is not None
        assert lv.grade["grader_version"] == GRADER_VERSION
        assert set(lv.grade) == {
            "grader_version",
            "rule",
            "fence_index",
            "fence_count",
        }
        assert lv.validation["passed"] is True
        serialized = serialize_level(lv)
        assert serialized["grade"] == lv.grade
        # The fenced code was extracted through the same grading path.
        assert lv.code == "def add_job(self, job): pass"


class _FinishReasonClient:
    """Client exposing last_finish_reason from a per-call sequence (gpumod-dkvl)."""

    def __init__(self, reasons: list[str], response: str = "def add_job(self, job): pass") -> None:
        self._reasons = reasons
        self._i = 0
        self.last_finish_reason = None
        self.last_timing = None
        self.last_reasoning_content = ""
        self._response = response

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        self.last_finish_reason = self._reasons[min(self._i, len(self._reasons) - 1)]
        self._i += 1
        return self._response


class TestTruncationHandling:
    """gpumod-dkvl: finish_reason=='length' marks invalid samples excluded from the mean."""

    @pytest.mark.asyncio
    async def test_all_length_excluded_from_mean(self) -> None:
        config = BenchmarkConfig(model_id="m", iterations=2)
        runner = BenchmarkRunner(config)
        runner.set_client(_FinishReasonClient(["length"]))
        await runner.run()
        report = runner.generate_report()
        assert report["stats"] is None
        assert report["n_invalid"] == 10  # 5 levels x 2 iterations
        assert report["n_valid_iterations"] == 0
        assert report["caveat"] is not None

    @pytest.mark.asyncio
    async def test_one_length_excludes_that_iteration(self) -> None:
        config = BenchmarkConfig(model_id="m", iterations=2)
        runner = BenchmarkRunner(config)
        runner.set_client(_FinishReasonClient(["length"] + ["stop"] * 9))
        await runner.run()
        report = runner.generate_report()
        assert report["n_invalid"] == 1
        assert report["n_valid_iterations"] == 1
        assert report["stats"] is not None
        assert report["caveat"] is not None
