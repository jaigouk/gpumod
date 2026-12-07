#!/usr/bin/env python3
"""Qwen3.6 vs Gemma4 architecture comparison benchmark.

Compares coding performance across different model architectures:
- Qwen3.6-27B (dense, Q4_K_M)
- Qwen3.6-35B-A3B (MoE, UD-Q4_K_S)
- Gemma 4 E4B (dense, BF16)

Reuses v2 methodology from the Qwen3.5 provider comparison benchmark.

Usage:
    python scripts/run_qwen36_benchmark.py --model qwen36-27b
    python scripts/run_qwen36_benchmark.py --model gemma4-e4b
    python scripts/run_qwen36_benchmark.py --model all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gpumod.benchmarks.coding.grading import GRADER_VERSION, grade_level
from gpumod.benchmarks.coding.levels import (
    LEVEL_REGISTRY,
    PytestValidator,
    get_level,
)
from gpumod.benchmarks.coding.llm_client import LlamaCppClient
from gpumod.benchmarks.coding.metrics_collector import DefaultMetricsCollector
from gpumod.benchmarks.coding.result_schema import (
    TIMING_LEVEL_KEYS,
    LevelArtifact,
    serialize_level,
)
from gpumod.benchmarks.coding.sampler_config import get_config
from gpumod.benchmarks.coding.scoring import calculate_confidence_interval, calculate_stats
from gpumod.benchmarks.model_registry import REGISTRY, ModelSpec
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer
from gpumod.benchmarks.protocol import (
    ArmProtocol,
    BenchProtocol,
    load_protocol,
)
from gpumod.benchmarks.protocol import (
    arm as protocol_arm,
)
from gpumod.benchmarks.protocol import (
    stamp as protocol_stamp,
)

DEFAULT_OUTPUT_DIR = Path("docs/benchmarks/20260423_qwen36_gemma4_comparison")


def _model_identity(model: ModelSpec) -> dict[str, Any]:
    """Identity-only view for the result JSON ``"model"`` object.

    Keeps the schema identical to the pre-refactor ``asdict(ModelConfig)``
    output (9 keys, sampler as ``to_dict()``) — the ``normalizer`` and
    ``max_tokens`` fields are intentionally excluded (a normalizer is not
    JSON-serializable and was never part of the schema). Consumers like
    ``scripts/run_benchmarks.py`` merge coding results on ``model.id``.
    """
    return {
        "id": model.id,
        "name": model.name,
        "architecture": model.architecture,
        "repo": model.repo,
        "quant": model.quant,
        "file": model.file,
        "port": model.port,
        "service_id": model.service_id,
        "sampler": model.sampler.to_dict(),
    }


async def _level_perf_fields(client: Any, *, errored: bool) -> dict[str, Any]:
    """Per-level token/timing fields for ``LevelArtifact`` (gpumod-hs69.3).

    Every field is ``None`` when the request errored, so a previous level's
    timing can never be recorded against a failed one. ``reasoning_tokens``
    resolves as: usage details (vLLM) -> ``client.count_tokens(reasoning)``
    (llama-server, which never reports it) when reasoning is non-empty -> None.
    """
    fields: dict[str, Any] = dict.fromkeys((*TIMING_LEVEL_KEYS, "reasoning_tokens"))
    if errored:
        return fields

    timing = client.last_timing or {}
    for key in TIMING_LEVEL_KEYS:
        fields[key] = timing.get(key)

    reasoning_tokens = client.last_reasoning_tokens
    reasoning = client.last_reasoning_content
    if reasoning_tokens is None and reasoning:
        reasoning_tokens = await client.count_tokens(reasoning)
    fields["reasoning_tokens"] = reasoning_tokens
    return fields


@dataclass
class IterationResult:
    iteration: int
    levels: list[LevelArtifact]
    total_score: int
    levels_passed: int
    metrics: dict[str, Any]
    timestamp: str


@dataclass
class BenchmarkRun:
    model: ModelSpec
    config: dict[str, Any]
    iterations: list[IterationResult]
    summary: dict[str, Any]
    started_at: str
    completed_at: str


class ArchitectureBenchmark:
    """Runs coding benchmarks comparing different model architectures."""

    def __init__(
        self,
        model: ModelSpec,
        base_url: str = "http://localhost:8080",
        iterations: int = 15,
        output_dir: Path | None = None,
        max_tokens: int = 32768,
        protocol_stamp: dict[str, str] | None = None,
    ) -> None:
        self.model = model
        # gpumod-n40t.1: written into the result JSON only under --protocol.
        self.protocol_stamp = protocol_stamp
        self.base_url = base_url
        self.iterations = iterations
        self.output_dir = output_dir or DEFAULT_OUTPUT_DIR
        self.validator = PytestValidator(timeout_seconds=30)
        self.client: LlamaCppClient | None = None
        # gpumod-76l.3: 900s (was 300s) to give MTP/thinking-mode runs
        # enough budget to finish on L4/L5. At ~10 t/s observed for MTP,
        # 300s only buys ~3000 tokens — easily truncated by long
        # <think> blocks, producing SyntaxError in extracted code.
        self.client_timeout = 900.0
        # gpumod-76l.3: Unsloth recommends 32768 max output tokens for
        # Qwen3.6 general queries. Without this, thinking-mode models can
        # consume the entire ctx-size (40960) and never emit code. Override via
        # --max-tokens for degenerate small/low-bit models that ramble (e.g. E2B Q2).
        self.max_tokens = max_tokens
        self.metrics_collector = DefaultMetricsCollector()

    async def run(self) -> BenchmarkRun:
        started_at = datetime.now(UTC).isoformat()
        self.client = LlamaCppClient(base_url=self.base_url, timeout=self.client_timeout)

        print(f"\n{'=' * 60}")
        print(f"Benchmarking: {self.model.name} ({self.model.quant})")
        print(f"Architecture: {self.model.architecture}")
        print(f"Repository: {self.model.repo}")
        print(f"Iterations: {self.iterations}")
        print(f"{'=' * 60}\n")

        iteration_results: list[IterationResult] = []

        for i in range(self.iterations):
            print(f"\n--- Iteration {i + 1}/{self.iterations} ---")
            self.metrics_collector.measure_vram()
            result = await self._run_iteration(i + 1)
            iteration_results.append(result)
            print(f"  Score: {result.total_score}/100 ({result.levels_passed}/5 levels)")

        completed_at = datetime.now(UTC).isoformat()

        scores = [r.total_score for r in iteration_results]
        stats = calculate_stats(scores)
        ci = calculate_confidence_interval(scores)

        all_tps: list[float] = []
        all_vram_peak: list[int] = []
        for r in iteration_results:
            if "mean_tps" in r.metrics:
                all_tps.append(r.metrics["mean_tps"])
            if "vram_peak_mb" in r.metrics:
                all_vram_peak.append(r.metrics["vram_peak_mb"])

        summary = {
            "scores": scores,
            "stats": stats,
            "confidence_interval": ci,
            "tps": {
                "mean": sum(all_tps) / len(all_tps) if all_tps else None,
                "values": all_tps,
            },
            "vram_peak_mb": max(all_vram_peak) if all_vram_peak else None,
        }

        run = BenchmarkRun(
            model=self.model,
            config={
                "base_url": self.base_url,
                "iterations": self.iterations,
                "sampler": self.model.sampler.to_dict(),
                "levels": list(LEVEL_REGISTRY.keys()),
            },
            iterations=iteration_results,
            summary=summary,
            started_at=started_at,
            completed_at=completed_at,
        )

        self._save_artifacts(run)
        await self.client.close()
        return run

    async def _run_iteration(self, iteration: int) -> IterationResult:
        assert self.client is not None

        level_artifacts: list[LevelArtifact] = []
        total_score = 0
        levels_passed = 0

        for level_num in sorted(LEVEL_REGISTRY.keys()):
            level_def = get_level(level_num)
            print(f"  L{level_num}: {level_def.name}...", end=" ", flush=True)

            start_time = time.perf_counter()
            timestamp = datetime.now(UTC).isoformat()

            errored = False
            try:
                response = await self.client.generate(
                    level_def.prompt,
                    max_tokens=self.max_tokens,
                    **self.model.sampler.to_dict(),
                )
            except Exception as e:
                response = f"ERROR: {e}"
                errored = True
            # gpumod-76l.3: Prefer `content` (the model's final answer);
            # `reasoning_content` holds the chain-of-thought, which often
            # contains DRAFT code the model later refined or rejected.
            # Picking from reasoning first means we grab a draft and miss
            # the polished final code.
            # gpumod-hs69.3: an errored call has no reasoning of its own; never
            # carry a previous level's reasoning into this artifact.
            reasoning = "" if errored else self.client.last_reasoning_content
            # gpumod-nor9: extraction goes through the model's ResponseNormalizer
            # (default CodeAnswerNormalizer when the spec leaves it None). The
            # normalizer strips closed <think> blocks first so the fence search
            # sees only the post-</think> final answer (gpumod-msy8). Content
            # wins when it is fenced or parses as unfenced Python
            # (gpumod-hs69.33); only empty or prose-only content falls back to
            # reasoning_content. Raw `response` is kept for the artifact below.
            normalizer = self.model.normalizer or CodeAnswerNormalizer()
            # gpumod-n40t.3: one grading path — grade_level composes
            # normalise -> extract -> validate and records grader provenance,
            # which travels in the level artifact's "grade" block.
            grade = grade_level(
                response,
                reasoning,
                level=level_def,
                normalizer=normalizer,
                validator=self.validator,
                grader_version=GRADER_VERSION,
            )
            validation_result = grade.validation
            code = grade.code
            # Artifact preserves the RAW response (incl. any <think> trace) plus
            # reasoning_content for post-hoc debugging, even though extraction
            # used the think-stripped final answer.
            artifact_response = (
                f"<reasoning_content>\n{reasoning}\n</reasoning_content>\n\n"
                f"<content>\n{response}\n</content>"
                if reasoning
                else response
            )

            end_time = time.perf_counter()
            duration = end_time - start_time

            # gpumod-hs69.3: an errored level records NO generation sample.
            # Its timing may be stale, and a fabricated token count from the
            # "ERROR: ..." text would drag mean_tps (and summary.tps.mean)
            # towards zero.
            if not errored:
                self._record_generation(response, duration)

            perf = await _level_perf_fields(self.client, errored=errored)

            passed = validation_result.passed
            points = level_def.points if passed else 0

            if passed:
                total_score += points
                levels_passed += 1
                print(f"PASS (+{points})")
            else:
                print(f"FAIL ({validation_result.error or 'failed'})")

            # gpumod-76l.3: artifact stores tagged reasoning+content so
            # we can post-mortem mismatch between what the model said and
            # what _extract_code returned, without losing either field.
            artifact = LevelArtifact(
                level=level_num,
                name=level_def.name,
                points_possible=level_def.points,
                prompt=level_def.prompt,
                response=artifact_response,
                validation={
                    "passed": validation_result.passed,
                    "pass_rate": validation_result.pass_rate,
                    "tests_passed": validation_result.tests_passed,
                    "tests_total": validation_result.tests_total,
                    "error": validation_result.error,
                },
                points_earned=points,
                duration_seconds=duration,
                timestamp=timestamp,
                **perf,
                # gpumod-hs69.33: the exact string the validator scored;
                # _save_artifacts writes it verbatim (one extraction path).
                code=code,
                # gpumod-n40t.3: grader provenance (grader_version, rule,
                # fence_index, fence_count); serialize_level emits it only
                # when set, so legacy readers see no change.
                grade=grade.provenance,
            )
            level_artifacts.append(artifact)

        metrics = self.metrics_collector.get_iteration_metrics()

        return IterationResult(
            iteration=iteration,
            levels=level_artifacts,
            total_score=total_score,
            levels_passed=levels_passed,
            metrics=metrics,
            timestamp=datetime.now(UTC).isoformat(),
        )

    def _record_generation(self, response: str, duration: float) -> None:
        """Feed one successful level's timing into the metrics collector."""
        assert self.client is not None
        draft_n: int | None = None
        draft_n_accepted: int | None = None
        timing = self.client.last_timing
        if timing:
            tokens = timing.get("generated_tokens", 0)
            gen_ms = timing.get("generation_ms", 0.0)
            ttft = timing.get("prompt_ms", 0) / 1000
            gen_duration = gen_ms / 1000 if gen_ms > 0 else duration
            draft_n = timing.get("draft_n")
            draft_n_accepted = timing.get("draft_n_accepted")
        else:
            tokens = len(response) // 4 if response else 0
            ttft = duration * 0.1
            gen_duration = duration

        self.metrics_collector.record_generation(
            tokens=tokens,
            duration_seconds=gen_duration,
            ttft_seconds=ttft,
            draft_n=draft_n,
            draft_n_accepted=draft_n_accepted,
        )

    def _save_artifacts(self, run: BenchmarkRun) -> None:
        model_id = run.model.id
        artifacts_dir = self.output_dir / "artifacts" / model_id
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        json_path = self.output_dir / f"result_{model_id}.json"
        with open(json_path, "w") as f:
            json.dump(self._serialize_run(run), f, indent=2)
        print(f"\nSaved: {json_path}")

        for iteration in run.iterations:
            iter_dir = artifacts_dir / f"iter_{iteration.iteration:02d}"
            iter_dir.mkdir(exist_ok=True)

            for level in iteration.levels:
                response_path = iter_dir / f"L{level.level}_response.txt"
                with open(response_path, "w") as f:
                    f.write(level.response)

                # gpumod-hs69.33: write the code the validator actually scored
                # (captured in _run_iteration); no re-extraction here. The full
                # raw response is preserved verbatim in L*_response.txt above.
                code_path = iter_dir / f"L{level.level}_code.py"
                with open(code_path, "w") as f:
                    f.write(level.code)

            summary_path = iter_dir / "summary.json"
            with open(summary_path, "w") as f:
                json.dump(
                    {
                        "iteration": iteration.iteration,
                        "total_score": iteration.total_score,
                        "levels_passed": iteration.levels_passed,
                        "metrics": iteration.metrics,
                        "timestamp": iteration.timestamp,
                        # gpumod-hs69.3: same serializer as result_<model>.json.
                        "levels": [serialize_level(lv) for lv in iteration.levels],
                    },
                    f,
                    indent=2,
                )

        print(f"Saved artifacts: {artifacts_dir}")

    def _serialize_run(self, run: BenchmarkRun) -> dict[str, Any]:
        result: dict[str, Any] = {
            "model": _model_identity(run.model),
            "config": run.config,
            "iterations": [
                {
                    "iteration": it.iteration,
                    "total_score": it.total_score,
                    "levels_passed": it.levels_passed,
                    "metrics": it.metrics,
                    "timestamp": it.timestamp,
                    "levels": [serialize_level(lv) for lv in it.levels],
                }
                for it in run.iterations
            ],
            "summary": run.summary,
            "started_at": run.started_at,
            "completed_at": run.completed_at,
        }
        # gpumod-n40t.1: present only under --protocol; legacy runs have no key.
        if self.protocol_stamp is not None:
            result["protocol"] = self.protocol_stamp
        return result


def _save_combined_results(all_runs: list[BenchmarkRun], output_dir: Path) -> None:
    combined_path = output_dir / "results_combined.json"
    combined = {
        "models": [_model_identity(r.model) for r in all_runs],
        "comparison": [
            {
                "model_id": r.model.id,
                "architecture": r.model.architecture,
                "stats": r.summary["stats"],
                "confidence_interval": r.summary["confidence_interval"],
                "tps": r.summary["tps"],
                "vram_peak_mb": r.summary["vram_peak_mb"],
            }
            for r in all_runs
        ],
        "timestamp": datetime.now(UTC).isoformat(),
    }
    with open(combined_path, "w") as f:
        json.dump(combined, f, indent=2)
    print(f"\nSaved combined results: {combined_path}")


def parse_args() -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args()
    if args.protocol is None and args.model is None:
        parser.error("--model is required without --protocol")
    if args.protocol is not None and args.arm is None:
        parser.error("--arm is required with --protocol")
    if args.arm is not None and args.protocol is None:
        parser.error("--arm is only valid with --protocol")
    return args


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Qwen3.6 vs Gemma4 architecture comparison benchmark",
    )
    # gpumod-n40t.1: --model OR --protocol PATH --arm ID.
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--model",
        # gpumod-nor9: choices derive from the registry — adding a known-arch
        # model is one REGISTRY entry, no runner edit.
        choices=[*sorted(REGISTRY), "all"],
        default=None,
        help="Model to benchmark (or 'all' for sequential run; without --protocol)",
    )
    source.add_argument(
        "--protocol",
        type=Path,
        default=None,
        help="BenchProtocol YAML the run follows (with --arm ID)",
    )
    parser.add_argument(
        "--arm",
        default=None,
        help="Arm id in --protocol (a REGISTRY id)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override llama.cpp server URL (default: use model's configured port)",
    )
    # gpumod-n40t.1: None sentinels -> 15/32768 without a protocol; under a
    # protocol an explicit differing value is refused (exit 2).
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Number of iterations per model (default: 15)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max output tokens per request (default: 32768; lower for degenerate models)",
    )
    return parser


def _refuse(parser: argparse.ArgumentParser, msg: str) -> NoReturn:
    parser.error(msg)  # exits 2


def _resolve_protocol(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[BenchProtocol, ArmProtocol] | None:
    """Load ``--protocol`` and derive the run from its arm (gpumod-n40t.1).

    Returns ``(protocol, arm)`` or ``None`` when the run is protocol-less.
    Every conflict with the explicit flags or the registry exits 2.
    """
    if args.protocol is None:
        return None
    try:
        protocol = load_protocol(args.protocol)
    except (OSError, ValueError) as exc:
        _refuse(parser, f"--protocol {args.protocol}: {exc}")
    try:
        a = protocol_arm(protocol, args.arm)
    except ValueError as exc:
        _refuse(parser, str(exc))
    if protocol.coding is None:
        _refuse(parser, f"protocol {args.protocol} has no coding section")
    assert protocol.coding is not None
    model = REGISTRY[a.id]
    if get_config(a.sampler) != model.sampler:
        _refuse(
            parser,
            f"arm {a.id}: protocol sampler {a.sampler!r} does not match the "
            f"registry sampler for {model.id}",
        )
    if protocol.grader_version != GRADER_VERSION:
        _refuse(
            parser,
            f"protocol pins grader_version {protocol.grader_version!r}, "
            f"runner grades with {GRADER_VERSION!r}",
        )
    if args.iterations is not None and args.iterations != protocol.coding.iterations:
        _refuse(
            parser,
            f"--iterations {args.iterations} conflicts with the protocol "
            f"({protocol.coding.iterations})",
        )
    if args.max_tokens is not None and args.max_tokens != protocol.coding.max_tokens:
        _refuse(
            parser,
            f"--max-tokens {args.max_tokens} conflicts with the protocol "
            f"({protocol.coding.max_tokens})",
        )
    args.iterations = protocol.coding.iterations
    args.max_tokens = protocol.coding.max_tokens
    args.model = a.id
    return protocol, a


async def main() -> int:
    parser = _build_parser()
    args = parse_args()
    resolved = _resolve_protocol(args, parser)
    pstamp = (
        protocol_stamp(resolved[0], args.protocol, resolved[1].id) if resolved else None
    )

    models = list(REGISTRY.values()) if args.model == "all" else [REGISTRY[args.model]]
    all_runs: list[BenchmarkRun] = []

    for model in models:
        base_url = args.base_url or f"http://localhost:{model.port}"

        benchmark = ArchitectureBenchmark(
            model=model,
            base_url=base_url,
            iterations=args.iterations or 15,
            output_dir=args.output_dir,
            max_tokens=args.max_tokens or 32768,
            protocol_stamp=pstamp,
        )

        run = await benchmark.run()
        all_runs.append(run)

        print(f"\n{'=' * 60}")
        print(f"Summary: {model.name} ({model.architecture})")
        print(f"{'=' * 60}")
        print(f"  Mean Score: {run.summary['stats']['mean']:.1f}")
        print(f"  Std Dev: {run.summary['stats']['std']:.1f}")
        print(f"  Min/Max: {run.summary['stats']['min']}/{run.summary['stats']['max']}")
        ci = run.summary["confidence_interval"]
        print(f"  95% CI: [{ci['lower']:.1f}, {ci['upper']:.1f}]")
        if run.summary["tps"]["mean"]:
            print(f"  Mean TPS: {run.summary['tps']['mean']:.1f}")
        if run.summary["vram_peak_mb"]:
            print(f"  VRAM Peak: {run.summary['vram_peak_mb']} MB")

    if len(all_runs) > 1:
        _save_combined_results(all_runs, args.output_dir)

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
