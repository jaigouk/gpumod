"""Benchmark runner for Qwen3.5 coding tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .sampler_config import THINKING_CODING, SamplerConfig
from .scoring import (
    BenchmarkResult,
    LevelResult,
    calculate_confidence_interval,
    calculate_stats,
)

# Spike recommendations
DEFAULT_ITERATIONS = 15
DEFAULT_CONTEXT_SIZE = 32768


class LLMClient(Protocol):
    """Protocol for LLM client interface."""

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate text from prompt."""
        ...


class MetricsCollector(Protocol):
    """Protocol for collecting performance metrics during benchmark."""

    def measure_vram(self) -> int | None:
        """Measure current VRAM usage in MB."""
        ...

    def record_generation(
        self,
        tokens: int,
        duration_seconds: float,
        ttft_seconds: float,
    ) -> None:
        """Record metrics for a single generation."""
        ...

    def get_iteration_metrics(self) -> dict[str, Any]:
        """Get aggregated metrics for the iteration and reset."""
        ...


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark run."""

    model_id: str
    iterations: int = DEFAULT_ITERATIONS
    context_size: int = DEFAULT_CONTEXT_SIZE
    sampler: SamplerConfig = field(default_factory=lambda: THINKING_CODING)


@dataclass
class BenchmarkLevel:
    """Definition of a benchmark level."""

    level: int
    name: str
    points: int
    prompt: str
    validator: Any  # Callable to validate response


class BenchmarkRunner:
    """Runs coding benchmarks against Qwen3.5 models."""

    def __init__(
        self,
        config: BenchmarkConfig,
        metrics_collector: MetricsCollector | None = None,
    ) -> None:
        self.config = config
        self._client: LLMClient | None = None
        self._results: list[BenchmarkResult] = []
        self._levels = self._create_levels()
        self.metrics_collector = metrics_collector

    @property
    def levels(self) -> list[BenchmarkLevel]:
        """Get benchmark levels."""
        return self._levels

    def _create_levels(self) -> list[BenchmarkLevel]:
        """Create benchmark level definitions."""
        # Basic levels for now - can be extended
        return [
            BenchmarkLevel(
                level=1,
                name="Basic Queue",
                points=25,
                prompt="Implement a basic job queue with add_job and get_result",
                validator=lambda x: "def add_job" in x,
            ),
            BenchmarkLevel(
                level=2,
                name="Retry with Backoff",
                points=25,
                prompt="Add retry logic with exponential backoff",
                validator=lambda x: "retry" in x.lower(),
            ),
            BenchmarkLevel(
                level=3,
                name="Priority Queue",
                points=25,
                prompt="Implement priority-based job scheduling",
                validator=lambda x: "priority" in x.lower(),
            ),
            BenchmarkLevel(
                level=4,
                name="Concurrency Bug Fix",
                points=15,
                prompt="Find and fix the race condition",
                validator=lambda x: "lock" in x.lower() or "Lock" in x,
            ),
            BenchmarkLevel(
                level=5,
                name="Multi-file Refactor",
                points=10,
                prompt="Split into multiple files",
                validator=lambda x: "__init__" in x,
            ),
        ]

    def set_client(self, client: LLMClient) -> None:
        """Set the LLM client for generation."""
        self._client = client

    async def run(self) -> list[BenchmarkResult]:
        """Run all benchmark iterations.

        Returns:
            List of BenchmarkResult for each iteration
        """
        if self._client is None:
            msg = "LLM client not set. Call set_client() first."
            raise RuntimeError(msg)

        self._results = []

        for iteration in range(self.config.iterations):
            # Measure VRAM before iteration
            if self.metrics_collector:
                self.metrics_collector.measure_vram()

            level_results = await self._run_iteration(iteration + 1)

            # Get iteration metrics
            iteration_metrics: dict[str, Any] = {}
            if self.metrics_collector:
                iteration_metrics = self.metrics_collector.get_iteration_metrics()

            result = BenchmarkResult(
                iteration=iteration + 1,
                levels=level_results,
                iteration_metrics=iteration_metrics,
            )
            self._results.append(result)

        return self._results

    async def _run_iteration(self, iteration: int) -> list[LevelResult]:
        """Run a single benchmark iteration."""
        assert self._client is not None
        import time

        level_results = []
        for level in self._levels:
            start_time = time.perf_counter()

            response = await self._client.generate(
                level.prompt,
                **self.config.sampler.to_dict(),
            )

            end_time = time.perf_counter()
            duration = end_time - start_time

            # Record generation metrics if collector available
            if self.metrics_collector:
                # Estimate tokens (rough: 4 chars per token)
                tokens = len(response) // 4 if response else 0
                self.metrics_collector.record_generation(
                    tokens=tokens,
                    duration_seconds=duration,
                    ttft_seconds=duration * 0.1,  # Estimate TTFT as 10% of total
                )

            # gpumod-dkvl: a generation cut off at the token/context wall
            # (finish_reason == "length") is an invalid sample, not a legitimate
            # 0. Mark it invalid, skip the validator (the answer is incomplete),
            # and let generate_report exclude it from the mean.
            finish_reason = getattr(self._client, "last_finish_reason", None)
            if finish_reason == "length":
                level_results.append(
                    LevelResult(
                        level=level.level,
                        name=level.name,
                        points=0,
                        passed=False,
                        invalid=True,
                    )
                )
                continue

            passed = level.validator(response)
            points = level.points if passed else 0

            level_results.append(
                LevelResult(
                    level=level.level,
                    name=level.name,
                    points=points,
                    passed=passed,
                )
            )

        return level_results

    def generate_report(self) -> dict[str, Any]:
        """Generate benchmark report with statistics.

        Returns:
            Dict with model_id, stats, confidence_interval, results, and metrics
        """
        if not self._results:
            msg = "No results. Call run() first."
            raise RuntimeError(msg)

        # gpumod-dkvl: iterations containing a truncated (invalid) level are
        # excluded from the mean so a wall-cut generation is not averaged in as
        # a legitimate 0. The exclusion count is surfaced in the report.
        valid_results = [r for r in self._results if r.n_invalid == 0]
        invalid_count = sum(r.n_invalid for r in self._results)
        scores = [r.total_score for r in valid_results]
        if scores:
            stats: dict[str, float] | None = calculate_stats(scores)
            ci: dict[str, float] | None = calculate_confidence_interval(scores)
        else:
            stats = None
            ci = None

        # Aggregate metrics across iterations
        metrics = self._aggregate_metrics()

        caveat = None
        if invalid_count:
            caveat = (
                f"{invalid_count} level(s) truncated at the token/context wall "
                "(finish_reason=='length') were excluded from the mean as invalid "
                "samples, not scored as legitimate 0s."
            )

        return {
            "model_id": self.config.model_id,
            "iterations": self.config.iterations,
            "context_size": self.config.context_size,
            "sampler": self.config.sampler.to_dict(),
            "stats": stats,
            "confidence_interval": ci,
            "metrics": metrics,
            "n_invalid": invalid_count,
            "n_valid_iterations": len(valid_results),
            "caveat": caveat,
            "results": [
                {
                    "iteration": r.iteration,
                    "total_score": r.total_score,
                    "levels_passed": r.levels_passed,
                    "n_invalid": r.n_invalid,
                }
                for r in self._results
            ],
        }

    def _aggregate_metrics(self) -> dict[str, Any]:
        """Aggregate metrics across all iterations."""
        if not self.metrics_collector:
            return {}

        # Collect all iteration metrics
        all_metrics: dict[str, list[float]] = {}
        for result in self._results:
            if result.iteration_metrics:
                for key, value in result.iteration_metrics.items():
                    if isinstance(value, int | float):
                        if key not in all_metrics:
                            all_metrics[key] = []
                        all_metrics[key].append(float(value))

        # Calculate means
        aggregated: dict[str, Any] = {}
        for key, values in all_metrics.items():
            if values:
                aggregated[key] = sum(values) / len(values)

        return aggregated
