"""Automatic failure triage for the coding benchmark (gpumod-n40t.4).

For every stored-failed level in a bench dir (top-level ``result_<id>.json``
only — ``result_agentworld_*`` and subdirectories are out of scope), triage
re-grades the stored response with the current grader and classifies why it
failed: ``errored`` / ``flaky`` (``--runs`` regrades disagree) /
``grader_drift`` (majority regrade disagrees with the stored verdict) /
``other_fence_passes`` / ``truncated`` (``generated_tokens >= max_tokens``).
``artefact_candidate`` is derived (c6a's pinned mapping): a failure is an
artefact candidate iff its reasons intersect ``ARTEFACT_REASONS``;
``truncated`` alone means real.

Triage classifies only. It never rewrites the result JSONs and never re-scores
a bench dir in place: output goes to ``--write OUT`` / ``--check OUT``.

CLI (``python -m gpumod.benchmarks.coding.failure_triage``)::

    failure_triage --bench-dir D [--model ID]... [--runs N]
        (--protocol P | --max-tokens N) [--jobs N] (--write OUT | --check OUT)

Exit 0 ok, 1 ``--check`` mismatch, 2 input error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from gpumod.benchmarks.coding.code_extraction import _parses, split_artifact_response
from gpumod.benchmarks.coding.grading import (
    GRADER_VERSION,
    Grade,
    Validator,
    grade_artifact,
    normalizer_for,
)
from gpumod.benchmarks.coding.levels import (
    PytestValidator,
    ValidationResult,
    get_level,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from gpumod.benchmarks.coding.levels import LevelDefinition

Reason = Literal["errored", "flaky", "grader_drift", "other_fence_passes", "truncated"]
Category = Literal["errored", "no_code", "syntax_error", "import_error", "timeout", "test_failure"]

#: c6a's pinned hint mapping: these reasons mean the stored failure may be a
#: benchmark artefact rather than a real model failure. ``truncated`` alone
#: means the answer hit the token cap — a real failure by construction.
ARTEFACT_REASONS: frozenset[Reason] = frozenset(
    {"errored", "flaky", "grader_drift", "other_fence_passes"}
)

_REASONS_ORDERED: tuple[Reason, ...] = (
    "errored",
    "flaky",
    "grader_drift",
    "other_fence_passes",
    "truncated",
)
_CATEGORIES_ORDERED: tuple[Category, ...] = (
    "errored",
    "no_code",
    "syntax_error",
    "import_error",
    "timeout",
    "test_failure",
)


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StoredGrade(_Strict):
    """The ``validation`` block as stored in the result JSON."""

    passed: bool
    tests_passed: int | None
    tests_total: int | None
    error: str | None


class RegradeRun(_Strict):
    """One re-validation run of the extracted code (``--runs`` times)."""

    passed: bool
    tests_passed: int
    tests_total: int
    error: str | None


class FailureRow(_Strict):
    """One stored-failed level with its triage evidence."""

    model_id: str
    iteration: int
    level: int
    category: Category  # failure kind of the graded code (first regrade run)
    reasons: tuple[Reason, ...]  # sorted, unique
    # gpumod-n40t.4 comment (2026-12-06): explicit entry for "stored failure
    # that passes under the current grader" (the pi screen it4 L4 shape).
    regraded_pass: bool
    artefact_candidate: bool  # == bool(ARTEFACT_REASONS & set(reasons)); validator enforces
    stored: StoredGrade
    regrade: tuple[RegradeRun, ...]  # len == the triage run count; () iff errored
    graded_fence: int | None
    fence_count: int
    passing_fences: tuple[int, ...]
    generated_tokens: int | None
    truncated: bool
    errored: bool

    @model_validator(mode="after")
    def _artefact_mapping(self) -> FailureRow:
        expected = bool(ARTEFACT_REASONS & set(self.reasons))
        if self.artefact_candidate != expected:
            raise ValueError(f"artefact_candidate must be {expected} for reasons {self.reasons}")
        if sorted(self.reasons) != list(self.reasons) or len(set(self.reasons)) != len(
            self.reasons
        ):
            raise ValueError("reasons must be sorted and unique")
        return self


class TriageFile(_Strict):
    """The triage output for one bench dir."""

    grader_version: str
    bench_dir: str  # cwd-relative
    runs: int
    max_tokens: int
    counts_by_category: dict[Category, int]  # every key present
    counts_by_reason: dict[Reason, int]  # every key present
    artefact_candidates: int
    failures: tuple[FailureRow, ...]  # sorted by (model_id, iteration, level)

    @model_validator(mode="after")
    def _invariants(self) -> TriageFile:
        keys = {(f.model_id, f.iteration, f.level) for f in self.failures}
        if len(keys) != len(self.failures):
            raise ValueError("duplicate (model_id, iteration, level) in failures")
        if list(self.failures) != sorted(
            self.failures, key=lambda f: (f.model_id, f.iteration, f.level)
        ):
            raise ValueError("failures must be sorted by (model_id, iteration, level)")
        for f in self.failures:
            if not f.errored and len(f.regrade) != self.runs:
                raise ValueError(
                    f"{f.model_id} it{f.iteration} L{f.level}: regrade must have "
                    f"{self.runs} runs, got {len(f.regrade)}"
                )
        if self.counts_by_category != {
            c: sum(1 for f in self.failures if f.category == c) for c in _CATEGORIES_ORDERED
        }:
            raise ValueError("counts_by_category must hold every category key")
        if self.counts_by_reason != {
            r: sum(1 for f in self.failures if r in f.reasons) for r in _REASONS_ORDERED
        }:
            raise ValueError("counts_by_reason must hold every reason key")
        if self.artefact_candidates != sum(1 for f in self.failures if f.artefact_candidate):
            raise ValueError("artefact_candidates must count artefact_candidate rows")
        return self


__all__ = [
    "ARTEFACT_REASONS",
    "FailureRow",
    "RegradeRun",
    "StoredGrade",
    "TriageFile",
]


# ---------------------------------------------------------------------------
# detectors
# ---------------------------------------------------------------------------


class _NullValidator:
    """Stand-in so the extraction pass never runs pytest itself."""

    def validate(self, code: str, test_code: str) -> ValidationResult:
        return ValidationResult(passed=False, pass_rate=0.0, tests_passed=0, tests_total=0)


class _TriageInputError(ValueError):
    """CLI input error (exit 2)."""


def resolve_max_tokens(protocol: Path | None, max_tokens: int | None) -> int:
    """Exactly one of ``--protocol`` / ``--max-tokens``; protocol takes coding.max_tokens."""
    if (protocol is None) == (max_tokens is None):
        raise _TriageInputError("exactly one of --protocol/--max-tokens is required")
    if max_tokens is not None:
        return max_tokens
    from gpumod.benchmarks.protocol import load_protocol

    try:
        coding = load_protocol(protocol).coding  # type: ignore[arg-type]
    except (OSError, ValueError) as exc:
        raise _TriageInputError(f"--protocol {protocol}: {exc}") from exc
    if coding is None:
        raise _TriageInputError(f"--protocol {protocol}: stage has no coding section")
    return coding.max_tokens


def _closed_python_fences(content: str) -> list[tuple[int, str]]:
    """(index, dedented code) of every CLOSED ```python fence in ``content``."""
    parts = content.split("```python")
    out: list[tuple[int, str]] = []
    for index, part in enumerate(parts[1:]):
        if "```" in part:  # closed
            code = textwrap.dedent(part.split("```")[0]).strip()
            out.append((index, code))
    return out


def _classify(
    stored_error: str | None, regrade0_error: str | None, regrade0_passed: bool, code: str
) -> Category:
    """The failure kind of the graded code (first regrade run)."""
    if not code.strip():
        return "no_code"
    if not _parses(code):
        return "syntax_error"
    error = stored_error if regrade0_passed else regrade0_error
    if error is None:
        return "test_failure"
    if "Timeout" in error:
        return "timeout"
    if "import error" in error or "No tests executed" in error:
        return "import_error"
    return "test_failure"


@dataclass(frozen=True)
class _RunSpec:
    """How a level is regraded (the CLI's knobs)."""

    max_tokens: int
    runs: int
    validator: Validator
    note: Callable[[str], None]


def _errored_row(
    model_id: str,
    iteration: int,
    level: int,
    stored: StoredGrade,
    generated_tokens: int | None,
    spec: _RunSpec,
) -> FailureRow:
    """The ``ERROR:``-prefixed shape: no regrade, no fence checks."""
    truncated = generated_tokens is not None and generated_tokens >= spec.max_tokens
    reasons: tuple[Reason, ...] = ("errored", "truncated") if truncated else ("errored",)
    return FailureRow(
        model_id=model_id,
        iteration=iteration,
        level=level,
        category="errored",
        reasons=reasons,
        regraded_pass=False,
        artefact_candidate=True,
        stored=stored,
        regrade=(),
        graded_fence=None,
        fence_count=0,
        passing_fences=(),
        generated_tokens=generated_tokens,
        truncated=truncated,
        errored=True,
    )


def _regraded_row(  # noqa: PLR0913 - the level key and its evidence are distinct inputs
    model_id: str,
    iteration: int,
    level: int,
    stored: StoredGrade,
    generated_tokens: int | None,
    text: str,
    grade: Grade,
    level_def: LevelDefinition,
    spec: _RunSpec,
) -> FailureRow:
    """Triage a non-errored stored failure: regrades + the other-fence sweep."""
    code = grade.extraction.code
    regrade = tuple(
        RegradeRun.model_validate(
            {
                "passed": v.passed,
                "tests_passed": v.tests_passed,
                "tests_total": v.tests_total,
                "error": v.error,
            }
        )
        for v in (spec.validator.validate(code, level_def.test_code) for _ in range(spec.runs))
    )
    reasons: list[Reason] = []
    if len({(r.passed, r.tests_passed) for r in regrade}) > 1:
        reasons.append("flaky")
    majority_passed = Counter(r.passed for r in regrade).most_common(1)[0][0]
    majority_tests = Counter(r.tests_passed for r in regrade).most_common(1)[0][0]
    if majority_passed != stored.passed or (
        stored.tests_passed is not None and majority_tests != stored.tests_passed
    ):
        reasons.append("grader_drift")
    regraded_pass = majority_passed and not stored.passed

    passing: set[int] = set()
    graded_fence = grade.extraction.fence_index
    _reasoning, content = split_artifact_response(text)
    for index, fence_code in _closed_python_fences(content):
        if index == graded_fence or not fence_code:
            continue
        if spec.validator.validate(fence_code, level_def.test_code).passed:
            passing.add(index)
    if passing:
        reasons.append("other_fence_passes")
    if regrade[0].passed and graded_fence is not None:
        passing.add(graded_fence)

    truncated = generated_tokens is not None and generated_tokens >= spec.max_tokens
    if truncated:
        reasons.append("truncated")
    return FailureRow(
        model_id=model_id,
        iteration=iteration,
        level=level,
        category=_classify(stored.error, regrade[0].error, regrade[0].passed, code),
        reasons=tuple(sorted(set(reasons))),
        regraded_pass=regraded_pass,
        artefact_candidate=bool(ARTEFACT_REASONS & set(reasons)),
        stored=stored,
        regrade=regrade,
        graded_fence=graded_fence,
        fence_count=grade.extraction.fence_count,
        passing_fences=tuple(sorted(passing)),
        generated_tokens=generated_tokens,
        truncated=truncated,
        errored=False,
    )


def _triage_one(
    model_id: str,
    iteration: int,
    level_dict: dict[str, Any],
    bench_dir: Path,
    spec: _RunSpec,
) -> FailureRow | None:
    """Triage one stored-failed level; ``None`` = no artifact to triage."""
    level = int(level_dict["level"])
    stored_validation = level_dict["validation"]
    assert isinstance(stored_validation, dict)
    # Stored JSONs carry extra keys (pass_rate, ...); the frozen schema keeps
    # exactly the four triage fields.
    stored = StoredGrade(
        passed=bool(stored_validation["passed"]),
        tests_passed=stored_validation.get("tests_passed"),
        tests_total=stored_validation.get("tests_total"),
        error=stored_validation.get("error"),
    )
    generated = level_dict.get("generated_tokens")
    artifact = (
        bench_dir / "artifacts" / model_id / f"iter_{iteration:02d}" / f"L{level}_response.txt"
    )
    if not artifact.is_file():
        spec.note(f"triage: skip {model_id} it{iteration} L{level}: no {artifact.name} artifact")
        return None
    text = artifact.read_text()
    level_def = get_level(level)
    grade = grade_artifact(
        text,
        level=level_def,
        normalizer=normalizer_for(model_id),
        validator=_NullValidator(),
        grader_version=GRADER_VERSION,
    )
    generated_tokens = int(generated) if generated is not None else None
    if text.startswith("ERROR:"):
        return _errored_row(model_id, iteration, level, stored, generated_tokens, spec)
    return _regraded_row(
        model_id, iteration, level, stored, generated_tokens, text, grade, level_def, spec
    )


def _failed_levels(
    bench_dir: Path, models: Sequence[str]
) -> Iterator[tuple[str, int, dict[str, Any]]]:
    """Stored failures from the TOP-LEVEL ``result_<id>.json`` files only."""
    for result_path in sorted(bench_dir.glob("result_*.json")):
        if result_path.name.startswith("result_agentworld_"):
            continue
        model_id = result_path.name[len("result_") : -len(".json")]
        if models and model_id not in models:
            continue
        try:
            data = json.loads(result_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise _TriageInputError(f"{result_path}: {exc}") from exc
        for iteration_data in data.get("iterations", []):
            iteration = int(iteration_data["iteration"])
            for level_dict in iteration_data.get("levels", []):
                validation = level_dict.get("validation", {})
                if isinstance(validation, dict) and validation.get("passed") is False:
                    yield model_id, iteration, level_dict


def triage_bench_dir(
    bench_dir: Path,
    *,
    max_tokens: int,
    runs: int = 3,
    models: Sequence[str] = (),
    validator: Validator | None = None,
    jobs: int = 8,
    note: Callable[[str], None] = print,
) -> TriageFile:
    """Triage every stored-failed level in ``bench_dir`` (top-level results only)."""
    if not bench_dir.is_dir():
        raise _TriageInputError(f"--bench-dir {bench_dir}: not a directory")
    if validator is None:
        validator = PytestValidator()
    items = sorted(
        _failed_levels(bench_dir, models),
        key=lambda item: (item[0], item[1], int(item[2]["level"])),
    )
    note(f"triage: {len(items)} stored-failed level(s) under {bench_dir}")

    spec = _RunSpec(max_tokens=max_tokens, runs=runs, validator=validator, note=note)

    def _work(item: tuple[str, int, dict[str, Any]]) -> FailureRow | None:
        model_id, iteration, level_dict = item
        return _triage_one(model_id, iteration, level_dict, bench_dir, spec)

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        rows = [row for row in pool.map(_work, items) if row is not None]
    rows.sort(key=lambda r: (r.model_id, r.iteration, r.level))
    counts_by_category: dict[Category, int] = dict.fromkeys(
        ("errored", "no_code", "syntax_error", "import_error", "timeout", "test_failure"), 0
    )
    counts_by_reason: dict[Reason, int] = dict.fromkeys(
        ("errored", "flaky", "grader_drift", "other_fence_passes", "truncated"), 0
    )
    for row in rows:
        counts_by_category[row.category] += 1
        for reason in row.reasons:
            counts_by_reason[reason] += 1
    bench_rel = os.path.relpath(bench_dir.resolve(), Path.cwd().resolve())
    return TriageFile(
        grader_version=GRADER_VERSION,
        bench_dir=bench_rel,
        runs=runs,
        max_tokens=max_tokens,
        counts_by_category=counts_by_category,
        counts_by_reason=counts_by_reason,
        artefact_candidates=sum(1 for r in rows if r.artefact_candidate),
        failures=tuple(rows),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0911 - CLI dispatcher
    parser = argparse.ArgumentParser(prog="failure_triage", description=__doc__)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--write", type=Path, default=None)
    parser.add_argument("--check", type=Path, default=None)
    args = parser.parse_args(argv)

    def _input_error(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)  # noqa: T201
        return 2

    if (args.protocol is None) == (args.max_tokens is None):
        return _input_error("exactly one of --protocol/--max-tokens is required")
    if (args.write is None) == (args.check is None):
        return _input_error("exactly one of --write/--check is required")
    if args.runs < 1:
        return _input_error("--runs must be >= 1")
    try:
        max_tokens = resolve_max_tokens(args.protocol, args.max_tokens)
    except _TriageInputError as exc:
        return _input_error(str(exc))
    try:
        triage = triage_bench_dir(
            args.bench_dir,
            max_tokens=max_tokens,
            runs=args.runs,
            models=args.model,
            jobs=args.jobs,
        )
    except _TriageInputError as exc:
        return _input_error(str(exc))
    payload = triage.model_dump_json()
    if args.write is not None:
        args.write.write_text(payload + "\n")
        print(  # noqa: T201
            f"triage: wrote {args.write} ({len(triage.failures)} failures, "
            f"{triage.artefact_candidates} artefact candidates)"
        )
        return 0
    assert args.check is not None
    try:
        stored = TriageFile.model_validate_json(args.check.read_text())
    except (OSError, ValidationError) as exc:
        print(f"check: mismatch: {exc}")  # noqa: T201
        return 1
    if stored != triage:
        print(f"check: mismatch: {args.check} is stale")  # noqa: T201
        return 1
    print(  # noqa: T201
        f"check: ok ({len(triage.failures)} failures,"
        f" {triage.artefact_candidates} artefact candidates)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
