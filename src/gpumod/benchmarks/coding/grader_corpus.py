"""Grader regression corpus (gpumod-n40t.3).

A committed manifest of real stored level responses with the grade the CURRENT
grader produces for each, plus a checker that fails on any unacknowledged
change — so an extraction-rule change that flips a pass to a fail cannot ship
unseen. R3a pins fence-v1 behaviour; R3b proves fence-v2 against the same
manifest (changed rows are re-acked via ``update``).

Subcommands (``python -m gpumod.benchmarks.coding.grader_corpus``):

- ``build``   select rows from git-tracked artifacts, compute expectations with
  the current grader, write the manifest. Selection: (a) every response with
  >= 2 python fences after normalisation, (b) every stored-failed level, (c)
  per (bench dir, model) the first 2 stored-passed levels by path order.
  ``expected_passed`` comes from re-validation (never from the stored result
  JSONs, which may predate earlier fixes); disagreements are printed.
- ``check``   fast (default): re-extract every row, compare code sha / rule /
  fence_index; exit 1 on any unacknowledged change. ``--validate`` also
  re-validates: exit 1 on a pass->fail flip not covered by the row's ``ack``;
  fail->pass is printed as information.
- ``update``  rewrite expectations from the current grader after an intended
  grader change. Changed rows keep their old expectation in ``previous`` and
  get ``ack = "<ticket>: <reason>"``. A pass->fail flip is never acked
  automatically: each needs its own ``--ack-pass-to-fail <artifact>``, and
  ``update`` exits 1 (writing nothing) listing the unacknowledged ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from gpumod.benchmarks.coding.grading import (
    GRADER_VERSION,
    RULES,
    grade_artifact,
    normalizer_for,
)
from gpumod.benchmarks.coding.levels import PytestValidator, ValidationResult, get_level

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from gpumod.benchmarks.coding.code_extraction import Extraction

MANIFEST_DEFAULT = Path("tests/fixtures/grader_corpus.jsonl")
_ERROR_PREFIX = "ERROR:"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PreviousGrade(_Strict):
    """The expectation a row had before its last ``update``."""

    grader_version: str
    passed: bool
    code_sha256: str


class CorpusRow(_Strict):
    """One manifest row: a stored artifact and the grade expected of it."""

    artifact: str  # repo-relative path to L<n>_response.txt (git-tracked only)
    model_id: str
    level: int
    expected_passed: bool  # current grade at build time (re-validated)
    expected_code_sha256: str  # sha256 of the extracted code at build time
    expected_rule: str
    expected_fence_index: int | None
    grader_version: str  # the version the expectations were computed with
    previous: PreviousGrade | None = None  # expectation before the last update
    ack: str | None = None  # "<ticket>: <reason>" for an accepted grade change


@dataclass(frozen=True)
class UpdateRequest:
    """Arguments of one ``update`` run (gpumod-n40t.3)."""

    ticket: str
    reason: str
    ack_pass_to_fail: tuple[str, ...] = ()


class CorpusError(RuntimeError):
    """A corpus operation cannot proceed (bad arguments, unacked flips)."""


@dataclass(frozen=True)
class _Ctx:
    """Where an artifact sits: (bench, model_id, iteration, level)."""

    bench: str
    model_id: str
    iteration: int
    level: int


# ---------------------------------------------------------------------------
# artifact discovery and context
# ---------------------------------------------------------------------------


def git_env() -> dict[str, str]:
    """Environment without GIT_* overrides.

    Git runs hook processes with ``GIT_INDEX_FILE`` pointing at the commit's
    lock index; subprocesses spawned there (e.g. tests) must not read or write
    that index.
    """
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def repo_root(start: Path | None = None) -> Path:
    """The enclosing git worktree root (``git rev-parse --show-toplevel``)."""
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],  # noqa: S607 - resolved via PATH
        cwd=start or Path.cwd(),
        capture_output=True,
        text=True,
        check=True,
        env=git_env(),
    )
    return Path(out.stdout.strip())


def tracked_artifacts(root: Path) -> list[str]:
    """Git-tracked ``L<n>_response.txt`` paths, sorted (never untracked files)."""
    out = subprocess.run(
        ["git", "ls-files", "docs/benchmarks", "*_response.txt"],  # noqa: S607
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
        env=git_env(),
    )
    names = [line for line in out.stdout.splitlines() if line.endswith("_response.txt")]
    return sorted(set(names))


def _ctx_of(artifact: str) -> _Ctx | None:
    """Parse ``docs/benchmarks/<bench>[/sub]/artifacts/<model>/iter_<NN>/L<n>_response.txt``.

    A nested bench sub-directory (e.g. ``.../<bench>/screen/artifacts/...``,
    the bqt2 screen layout) is folded into the bench id so
    ``_stored_passed`` keeps resolving ``result_<model>.json`` inside it
    (gpumod-n40t.4: without this the screen incident rows never enter the
    corpus; change approved by the tech-lead, R3a's file).
    """
    parts = Path(artifact).parts
    if len(parts) == 8 and parts[3] != "artifacts" and parts[4] == "artifacts":
        parts = (*parts[:2], f"{parts[2]}/{parts[3]}", *parts[4:])
    if len(parts) != 7 or parts[1] != "benchmarks" or parts[3] != "artifacts":
        return None
    if not parts[5].startswith("iter_") or not parts[5][5:].isdigit():
        return None
    name = parts[6]
    if not name.startswith("L") or not name.endswith("_response.txt"):
        return None
    level_str = name[1 : -len("_response.txt")]
    if not level_str.isdigit():
        return None
    return _Ctx(parts[2], parts[4], int(parts[5][5:]), int(level_str))


def _stored_passed(root: Path, ctx: _Ctx) -> bool | None:
    """The stored ``validation.passed`` for one artifact, or ``None`` if unknown.

    Reads the bench's ``result_<model>.json``; a missing file or missing entry
    is not an error (old benches) — it just excludes the row from selection
    (b)/(c).
    """
    result_path = root / "docs" / "benchmarks" / ctx.bench / f"result_{ctx.model_id}.json"
    if not result_path.is_file():
        return None
    try:
        data = json.loads(result_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    for it in data.get("iterations", []):
        if it.get("iteration") != ctx.iteration:
            continue
        for lv in it.get("levels", []):
            if lv.get("level") == ctx.level:
                return bool(lv.get("validation", {}).get("passed"))
    return None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _extraction_for(
    root: Path, artifact: str, grader_version: str
) -> tuple[_Ctx, Extraction] | None:
    """Normalise + extract one artifact under ``grader_version`` (no validation)."""
    ctx = _ctx_of(artifact)
    if ctx is None:
        return None
    try:
        pair = _grade_with(root, artifact, ctx, _NullValidator().validate, grader_version)
    except OSError:
        return None
    except Exception:  # pathological output must not crash the scan
        return None
    return ctx, pair[0]


def _grade_with(
    root: Path,
    artifact: str,
    ctx: _Ctx,
    validate_fn: Callable[[str, str], ValidationResult],
    grader_version: str = GRADER_VERSION,
) -> tuple[Extraction, ValidationResult | None, bool]:
    """Full grade of one artifact under ``grader_version``: extraction + re-validation.

    The third element is ``True`` when the stored response carries the runner's
    ``ERROR:`` prefix — those rows never reach pytest and are expected to fail.
    """
    text = (root / artifact).read_text()
    errored = text.startswith(_ERROR_PREFIX)
    level_def = get_level(ctx.level)
    grade = grade_artifact(
        text,
        level=level_def,
        normalizer=normalizer_for(ctx.model_id),
        validator=_NullValidator(),
        grader_version=grader_version,
    )
    if errored:
        return grade.extraction, None, True
    return grade.extraction, validate_fn(grade.code, level_def.test_code), False


class _NullValidator:
    """Stand-in validator so ``grade_artifact`` never runs pytest itself."""

    def validate(self, code: str, test_code: str) -> ValidationResult:
        return ValidationResult(passed=False, pass_rate=0.0, tests_passed=0, tests_total=0)


def _select(rows: dict[str, Extraction], stored: dict[str, bool | None]) -> list[str]:
    """Apply the build selection rules to ``(a)``-candidate artifacts.

    ``rows`` maps artifact -> extraction (fence_count included); ``stored``
    maps artifact -> the stored ``validation.passed`` (``None`` = unknown).
    """
    selected: dict[str, None] = {}
    passed_seen: dict[tuple[str, str], int] = {}
    for artifact, extraction in rows.items():  # sorted by artifact (dict is ordered)
        assert artifact in stored, artifact
        ctx = _ctx_of(artifact)
        assert ctx is not None
        if extraction.fence_count >= 2:  # (a) every multi-fence response
            selected[artifact] = None
            continue
        status = stored[artifact]
        if status is None:
            continue
        if not status:  # (b) every stored-failed level
            selected[artifact] = None
        else:  # (c) first 2 stored-passed levels per (bench, model)
            key = (ctx.bench, ctx.model_id)
            if passed_seen.get(key, 0) < 2:
                passed_seen[key] = passed_seen.get(key, 0) + 1
                selected[artifact] = None
    return sorted(selected)


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def _scan_artifacts(
    root: Path, artifacts: list[str], grader_version: str
) -> tuple[dict[str, Extraction], dict[str, _Ctx], dict[str, bool | None]]:
    """Pass 1: extraction provenance and stored status for every artifact."""
    extractions: dict[str, Extraction] = {}
    ctxs: dict[str, _Ctx] = {}
    stored: dict[str, bool | None] = {}
    for artifact in artifacts:
        pair = _extraction_for(root, artifact, grader_version)
        if pair is None:
            continue
        ctx, extraction = pair
        extractions[artifact] = extraction
        ctxs[artifact] = ctx
        stored[artifact] = _stored_passed(root, ctx)
    return extractions, ctxs, stored


def build_manifest(
    root: Path,
    *,
    grader_version: str = GRADER_VERSION,
    validate_fn: Callable[[str, str], ValidationResult] | None = None,
    jobs: int = 8,
    note: Callable[[str], None] = print,
) -> list[CorpusRow]:
    """Select rows and compute their expectations with the current grader.

    ``validate_fn`` defaults to the real ``PytestValidator``; tests inject a
    fake. ``expected_passed`` is the re-validation verdict (ERROR rows: False
    without a run); stored-vs-revalidated disagreements are printed, never
    silently trusted.
    """
    if grader_version not in RULES:
        msg = f"unknown grader_version {grader_version!r}"
        raise CorpusError(msg)
    if validate_fn is None:
        validate_fn = PytestValidator().validate
    artifacts = tracked_artifacts(root)
    if not artifacts:
        msg = "no tracked *_response.txt artifacts under docs/benchmarks"
        raise CorpusError(msg)
    extractions, ctxs, stored = _scan_artifacts(root, artifacts, grader_version)
    selected = _select(extractions, stored)
    note(f"build: {len(artifacts)} tracked artifacts, {len(selected)} selected")

    def _build_row(artifact: str) -> tuple[CorpusRow | None, bool]:
        ctx = ctxs[artifact]
        try:
            extraction, validation, errored = _grade_with(
                root, artifact, ctx, validate_fn, grader_version
            )
        except Exception as exc:  # pathological output must not crash the build
            note(f"build: skip {artifact}: {type(exc).__name__}: {exc}")
            return None, False
        passed = False if (errored or validation is None) else validation.passed
        old_status = stored[artifact]
        disagree = old_status is not None and old_status != passed and not errored
        if disagree:
            note(f"build: disagreement {artifact}: stored {old_status}, revalidated {passed}")
        return (
            CorpusRow(
                artifact=artifact,
                model_id=ctx.model_id,
                level=ctx.level,
                expected_passed=passed,
                expected_code_sha256=_sha256(extraction.code),
                expected_rule=extraction.rule,
                expected_fence_index=extraction.fence_index,
                grader_version=grader_version,
            ),
            disagree,
        )

    rows: list[CorpusRow] = []
    disagreements = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for row, disagree in pool.map(_build_row, selected):
            if row is not None:
                rows.append(row)
                disagreements += int(disagree)
    note(f"build: {len(rows)} rows, {disagreements} stored-vs-revalidated disagreements")
    return sorted(rows, key=lambda r: r.artifact)


# ---------------------------------------------------------------------------
# manifest I/O
# ---------------------------------------------------------------------------


def load_manifest(path: Path) -> list[CorpusRow]:
    lines = path.read_text().splitlines()
    rows = [CorpusRow.model_validate_json(line) for line in lines if line.strip()]
    if not rows:
        msg = f"{path}: empty manifest"
        raise CorpusError(msg)
    return rows


def save_manifest(path: Path, rows: Sequence[CorpusRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: r.artifact)
    path.write_text("".join(r.model_dump_json() + "\n" for r in ordered))


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------


def _validator_for(
    validate: bool, validate_fn: Callable[[str, str], ValidationResult] | None
) -> Callable[[str, str], ValidationResult]:
    """Fast mode never reads the validation result, so never run pytest there."""
    if not validate:
        return _NullValidator().validate
    return validate_fn if validate_fn is not None else PytestValidator().validate


def check_manifest(
    root: Path,
    rows: Sequence[CorpusRow],
    *,
    grader_version: str = GRADER_VERSION,
    validate: bool = False,
    validate_fn: Callable[[str, str], ValidationResult] | None = None,
    jobs: int = 8,
    note: Callable[[str], None] = print,
) -> int:
    """Re-grade every row; return the number of unacknowledged violations.

    Fast mode compares code sha / rule / fence_index; ``--validate`` also
    re-validates and counts pass->fail flips. A row whose recorded
    ``grader_version`` differs from the checked version is exactly where flips
    show up; its ``ack`` suppresses the violation.
    """
    validate_fn = _validator_for(validate, validate_fn)

    def _one(row: CorpusRow) -> str | None:
        ctx = _ctx_of(row.artifact)
        if ctx is None:
            return f"{row.artifact}: does not match the artifact layout"
        try:
            extraction, validation, _errored = _grade_with(
                root, row.artifact, ctx, validate_fn, grader_version
            )
        except Exception as exc:  # report, never crash the sweep
            return f"{row.artifact}: grader error {type(exc).__name__}: {exc}"
        sha = _sha256(extraction.code)
        changed = (
            sha != row.expected_code_sha256
            or extraction.rule != row.expected_rule
            or extraction.fence_index != row.expected_fence_index
        )
        if changed and row.ack is None:
            return (
                f"{row.artifact}: extraction changed under {grader_version} "
                f"(rule {row.expected_rule}->{extraction.rule}, "
                f"fence {row.expected_fence_index}->{extraction.fence_index}, "
                f"sha {row.expected_code_sha256[:12]}->{sha[:12]})"
            )
        if not validate or validation is None or validation.passed == row.expected_passed:
            return None
        if row.expected_passed and row.ack is None:
            # pass->fail: only an acked row may flip.
            return f"{row.artifact}: unacked pass->fail flip (re-validation failed)"
        if row.expected_passed:
            note(f"check: acked pass->fail {row.artifact}")
        else:
            note(f"check: fail->pass {row.artifact} (information)")
        return None

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        problems = [p for p in pool.map(_one, rows) if p is not None]
    for problem in problems:
        note(f"check: {problem}")
    return len(problems)


# ---------------------------------------------------------------------------
# update
# ---------------------------------------------------------------------------


def _merge_row(
    artifact: str,
    old: CorpusRow,
    fresh: CorpusRow | None,
    request: UpdateRequest,
    note: Callable[[str], None],
) -> CorpusRow | str | None:
    """Merge one refreshed row into the manifest.

    Returns the row (old or updated), the artifact name for an unacked
    pass->fail flip, or ``None`` to keep the old row verbatim.
    """
    if fresh is None:
        return None  # pathological/undecodable: keep as-is
    changed = (
        fresh.expected_code_sha256 != old.expected_code_sha256
        or fresh.expected_rule != old.expected_rule
        or fresh.expected_fence_index != old.expected_fence_index
        or fresh.expected_passed != old.expected_passed
        or old.grader_version != fresh.grader_version
    )
    if not changed:
        return old
    flip = old.expected_passed and not fresh.expected_passed
    if flip and artifact not in request.ack_pass_to_fail:
        return artifact
    acked = fresh.model_copy(
        update={
            "previous": PreviousGrade(
                grader_version=old.grader_version,
                passed=old.expected_passed,
                code_sha256=old.expected_code_sha256,
            ),
            "ack": f"{request.ticket}: {request.reason}",
        }
    )
    note(f"update: acked {artifact} ({'pass->fail' if flip else 'change'})")
    return acked


def _refresh_row(
    row: CorpusRow,
    root: Path,
    grader_version: str,
    validate_fn: Callable[[str, str], ValidationResult],
    note: Callable[[str], None],
) -> CorpusRow | None:
    """Re-grade one row with the current grader; ``None`` = keep the old row."""
    ctx = _ctx_of(row.artifact)
    if ctx is None:
        return None
    try:
        extraction, validation, errored = _grade_with(
            root, row.artifact, ctx, validate_fn, grader_version
        )
    except Exception as exc:
        note(f"update: keep {row.artifact} (grader error {type(exc).__name__})")
        return None
    passed = False if (errored or validation is None) else validation.passed
    return CorpusRow(
        artifact=row.artifact,
        model_id=row.model_id,
        level=row.level,
        expected_passed=passed,
        expected_code_sha256=_sha256(extraction.code),
        expected_rule=extraction.rule,
        expected_fence_index=extraction.fence_index,
        grader_version=grader_version,
    )


def update_manifest(
    root: Path,
    rows: Sequence[CorpusRow],
    request: UpdateRequest,
    *,
    grader_version: str = GRADER_VERSION,
    validate_fn: Callable[[str, str], ValidationResult] | None = None,
    jobs: int = 8,
    note: Callable[[str], None] = print,
) -> list[CorpusRow]:
    """Rewrite expectations from the current grader; return the new rows.

    Changed rows keep ``previous`` and get ``ack``. Pass->fail flips need their
    own ``--ack-pass-to-fail <artifact>``; unacknowledged ones abort with
    nothing written. Refuses without ``ticket``/``reason``.
    """
    if not request.ticket or not request.reason:
        msg = "update requires --ticket and --reason"
        raise CorpusError(msg)
    if grader_version not in RULES:
        msg = f"unknown grader_version {grader_version!r}"
        raise CorpusError(msg)
    if validate_fn is None:
        validate_fn = PytestValidator().validate
    by_path = {r.artifact: r for r in rows}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        refreshed = dict(
            zip(
                by_path,
                pool.map(
                    lambda r: _refresh_row(r, root, grader_version, validate_fn, note),
                    by_path.values(),
                ),
                strict=True,
            )
        )
    return _merge_all(by_path, refreshed, request, note)


def _merge_all(
    by_path: Mapping[str, CorpusRow],
    refreshed: Mapping[str, CorpusRow | None],
    request: UpdateRequest,
    note: Callable[[str], None],
) -> list[CorpusRow]:
    """Merge refreshed rows; abort on any pass->fail flip without an explicit ack."""
    new_rows: list[CorpusRow] = []
    pass_to_fail: list[str] = []
    for artifact, old in by_path.items():
        merged = _merge_row(artifact, old, refreshed[artifact], request, note)
        if isinstance(merged, str):
            pass_to_fail.append(merged)
            new_rows.append(old)
        elif merged is not None:
            new_rows.append(merged)
        else:
            new_rows.append(old)
    if pass_to_fail:
        for artifact in sorted(pass_to_fail):
            note(f"update: UNACKED pass->fail {artifact}")
        msg = (
            f"update: {len(pass_to_fail)} pass->fail flip(s) need "
            "--ack-pass-to-fail <artifact>; nothing written"
        )
        raise CorpusError(msg)
    return new_rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grader_corpus", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    manifest_help = f"manifest path (default {MANIFEST_DEFAULT})"

    p_build = sub.add_parser("build", help="select rows and write the manifest")
    p_build.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT, help=manifest_help)
    p_build.add_argument("--grader-version", default=GRADER_VERSION)
    p_build.add_argument("--jobs", type=int, default=8)

    p_check = sub.add_parser("check", help="re-grade every row; exit 1 on unacknowledged changes")
    p_check.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT, help=manifest_help)
    p_check.add_argument("--grader-version", default=GRADER_VERSION)
    p_check.add_argument("--validate", action="store_true", help="also re-validate (slow)")
    p_check.add_argument("--jobs", type=int, default=8)

    p_update = sub.add_parser("update", help="rewrite expectations after a grader change")
    p_update.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT, help=manifest_help)
    p_update.add_argument("--grader-version", default=GRADER_VERSION)
    p_update.add_argument("--ticket", default="")
    p_update.add_argument("--reason", default="")
    p_update.add_argument("--ack-pass-to-fail", action="append", default=[])
    p_update.add_argument("--jobs", type=int, default=8)

    args = parser.parse_args(argv)
    root = repo_root()
    try:
        if args.cmd == "build":
            rows = build_manifest(
                root, grader_version=args.grader_version, jobs=args.jobs, note=print
            )
            save_manifest(args.manifest, rows)
            print(f"wrote {args.manifest} ({len(rows)} rows)")  # noqa: T201
            return 0
        rows = load_manifest(args.manifest)
        if args.cmd == "check":
            violations = check_manifest(
                root,
                rows,
                grader_version=args.grader_version,
                validate=args.validate,
                jobs=args.jobs,
                note=print,
            )
            print(f"check: {len(rows)} rows, {violations} violation(s)")  # noqa: T201
            return 1 if violations else 0
        request = UpdateRequest(
            ticket=args.ticket, reason=args.reason, ack_pass_to_fail=tuple(args.ack_pass_to_fail)
        )
        new_rows = update_manifest(
            root, rows, request, grader_version=args.grader_version, jobs=args.jobs, note=print
        )
        save_manifest(args.manifest, new_rows)
        print(f"wrote {args.manifest} ({len(new_rows)} rows)")  # noqa: T201
        return 0
    except CorpusError as exc:
        print(f"error: {exc}")  # noqa: T201
        return 1


if __name__ == "__main__":
    sys.exit(main())
