#!/usr/bin/env python3
"""Re-score coding results from saved artifacts, in place (gpumod-hs69.34).

The coding runner keeps every raw level response in
``artifacts/<model>/iter_NN/L<n>_response.txt``. This tool re-grades them with
the fixed extraction path of gpumod-hs69.33 (model normalizer, default
``CodeAnswerNormalizer`` -> ``extract_code`` -> ``PytestValidator``), without
the GPU, and rewrites ONLY existing files. ``--ticket`` (required) names the
ticket whose grader change this rescore applies; it is recorded in the
``rescore`` block:

- ``result_<model>.json``: level validation + points, iteration totals,
  ``summary.scores`` / ``stats`` / ``confidence_interval``, plus a top-level
  ``rescore`` provenance block (``tool``, ``ticket``, ``rescored_at``, ...).
  tps, vram and perf fields stay untouched.
- ``artifacts/<model>/iter_NN/summary.json``
- ``artifacts/<model>/iter_NN/L<n>_code.py``

No new files are created; git history holds the originals. AgentWorld results
(``result_agentworld_*.json``) are skipped, as are results that already carry
a ``rescore`` block. Errored levels (response starts with ``ERROR:``) are not
re-validated and keep 0 points.

Usage::

    uv run python scripts/rescore_coding_artifacts.py <bench-dir> --ticket gpumod-<id>
        [--model ID ...] [--dry-run]
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from gpumod.benchmarks.coding.code_extraction import extract_code, split_artifact_response
from gpumod.benchmarks.coding.levels import PytestValidator, ValidationResult, get_level
from gpumod.benchmarks.coding.scoring import calculate_confidence_interval, calculate_stats
from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gpumod.benchmarks.normalizers import ResponseNormalizer

TOOL_NAME = "rescore_coding_artifacts.py"
_TICKET_RE = re.compile(r"^gpumod-[a-z0-9]+(\.[0-9]+)*$")
_ERROR_PREFIX = "ERROR:"


class RescoreError(Exception):
    """A result cannot be re-scored (e.g. a saved response file is missing)."""


class Validator(Protocol):
    def validate(self, code: str, test_code: str) -> ValidationResult: ...


@dataclass
class RescoreOutcome:
    model_id: str
    old_scores: list[int]
    new_scores: list[int]
    fail_to_pass: int
    pass_to_fail: int


def normalizer_for(model_id: str) -> ResponseNormalizer:
    spec = REGISTRY.get(model_id)
    if spec is not None and spec.normalizer is not None:
        return spec.normalizer
    return CodeAnswerNormalizer()


def grade_response(
    response: str, normalizer: ResponseNormalizer, validator: Validator, test_code: str
) -> tuple[str, ValidationResult]:
    """Same path as the runner after gpumod-hs69.33."""
    reasoning, content = split_artifact_response(response)
    code = extract_code(normalizer.extract_answer(content, reasoning))
    return code, validator.validate(code, test_code)


def recompute_iteration(iteration: dict[str, Any]) -> None:
    levels = iteration["levels"]
    iteration["total_score"] = sum(lv["points_earned"] for lv in levels)
    iteration["levels_passed"] = sum(1 for lv in levels if lv["validation"]["passed"])


def recompute_summary(summary: dict[str, Any], scores: Sequence[int]) -> None:
    summary["scores"] = list(scores)
    summary["stats"] = calculate_stats(scores)
    summary["confidence_interval"] = calculate_confidence_interval(scores)


def _validation_dict(result: ValidationResult) -> dict[str, Any]:
    return {
        "passed": result.passed,
        "pass_rate": result.pass_rate,
        "tests_passed": result.tests_passed,
        "tests_total": result.tests_total,
        "error": result.error,
    }


def _is_coding_result(path: Path, data: Any) -> bool:
    if path.name.startswith("result_agentworld_"):
        return False
    return isinstance(data, dict) and "iterations" in data and "model" in data


def _write_json(path: Path, data: Any) -> None:
    # Same encoding as the runner (json.dump(..., indent=2)), byte-compatible.
    path.write_text(json.dumps(data, indent=2))


def rescore_result_file(
    path: Path, *, validator: Validator, ticket: str, dry_run: bool = False
) -> RescoreOutcome | None:
    """Re-score one ``result_<model>.json``; ``None`` when skipped."""
    data = json.loads(path.read_text())
    if not _is_coding_result(path, data) or "rescore" in data:
        return None
    model_id: str = data["model"]["id"]
    normalizer = normalizer_for(model_id)
    artifacts = path.parent / "artifacts" / model_id
    new = copy.deepcopy(data)

    code_writes: dict[Path, str] = {}
    summary_writes: dict[Path, dict[str, Any]] = {}
    fail_to_pass = pass_to_fail = 0
    for iteration in new["iterations"]:
        iter_dir = artifacts / f"iter_{iteration['iteration']:02d}"
        for level in iteration["levels"]:
            response_path = iter_dir / f"L{level['level']}_response.txt"
            if not response_path.is_file():
                msg = f"{model_id}: missing saved response {response_path}; nothing written"
                raise RescoreError(msg)
            response = response_path.read_text()
            if response.startswith(_ERROR_PREFIX):
                continue
            test_code = get_level(level["level"]).test_code
            code, result = grade_response(response, normalizer, validator, test_code)
            was = bool(level["validation"]["passed"])
            fail_to_pass += int(result.passed and not was)
            pass_to_fail += int(was and not result.passed)
            level["validation"] = _validation_dict(result)
            level["points_earned"] = level["points_possible"] if result.passed else 0
            code_path = iter_dir / f"L{level['level']}_code.py"
            if code_path.exists():
                code_writes[code_path] = code
        recompute_iteration(iteration)
        summary_path = iter_dir / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            summary["total_score"] = iteration["total_score"]
            summary["levels_passed"] = iteration["levels_passed"]
            summary["levels"] = iteration["levels"]
            summary_writes[summary_path] = summary

    old_scores = list(data["summary"]["scores"])
    new_scores = [it["total_score"] for it in new["iterations"]]
    recompute_summary(new["summary"], new_scores)
    new["rescore"] = {
        "tool": TOOL_NAME,
        "ticket": ticket,
        "rescored_at": datetime.now(UTC).isoformat(),
        "previous_scores": old_scores,
        "flips": {"fail_to_pass": fail_to_pass, "pass_to_fail": pass_to_fail},
    }

    if not dry_run:
        for code_path, code in code_writes.items():
            code_path.write_text(code)
        for summary_path, summary in summary_writes.items():
            _write_json(summary_path, summary)
        _write_json(path, new)

    return RescoreOutcome(model_id, old_scores, new_scores, fail_to_pass, pass_to_fail)


def rescore_bench_dir(
    bench_dir: Path,
    *,
    validator: Validator,
    ticket: str,
    models: Sequence[str] | None = None,
    dry_run: bool = False,
) -> list[RescoreOutcome]:
    outcomes: list[RescoreOutcome] = []
    for path in sorted(bench_dir.glob("result_*.json")):
        if models is not None and path.name.removeprefix("result_")[:-5] not in models:
            continue
        outcome = rescore_result_file(path, validator=validator, ticket=ticket, dry_run=dry_run)
        if outcome is not None:
            outcomes.append(outcome)
    return outcomes


def _mean(scores: Sequence[int]) -> float:
    return sum(scores) / len(scores) if scores else 0.0


def _ticket_id(value: str) -> str:
    if not _TICKET_RE.fullmatch(value):
        msg = f"invalid ticket id {value!r}; expected e.g. gpumod-a7v7 or gpumod-hs69.33"
        raise argparse.ArgumentTypeError(msg)
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("bench_dir", type=Path)
    parser.add_argument(
        "--ticket",
        required=True,
        type=_ticket_id,
        help="ticket whose grader change this rescore applies (recorded in the rescore block)",
    )
    parser.add_argument("--model", action="append", dest="models", metavar="ID")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    try:
        outcomes = rescore_bench_dir(
            args.bench_dir,
            validator=PytestValidator(),
            ticket=args.ticket,
            models=args.models,
            dry_run=args.dry_run,
        )
    except RescoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    mode = "DRY RUN (nothing written)" if args.dry_run else "WRITTEN"
    print(f"{mode}: {args.bench_dir}")
    for o in outcomes:
        print(
            f"  {o.model_id}: mean {_mean(o.old_scores):.1f} -> {_mean(o.new_scores):.1f}"
            f"  fail->pass {o.fail_to_pass}  pass->fail {o.pass_to_fail}"
        )
    if not outcomes:
        print("  (no coding results re-scored)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
