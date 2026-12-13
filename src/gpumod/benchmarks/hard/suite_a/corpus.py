"""Suite A grader corpus: pinned extraction of stored H artifacts (gpumod-zuxw.5).

The suite A counterpart of :mod:`gpumod.benchmarks.coding.grader_corpus`
(which stays frozen and never sees H artifacts). Every git-tracked
``docs/benchmarks/<bench...>/hard/artifacts/<arm>/v<NNN>/H<n>_response.txt`` gets
one manifest row pinning what the suite A grader extracts from it, so a change
to ``fence-v2`` (H1/H2/H4) or ``multifile-v1`` (H3/H5) behaviour cannot ship
unseen.

The item is regenerated from the registered families: seed and frozen
``item_sha256`` come from the bench's ``items_A.json`` (matched by family +
variant), else ``--seed``. Extraction is the exact step ``grade_response`` runs
before the sandbox (unwrap -> arm normalizer -> ``run._extract``).

Subcommands (``python -m gpumod.benchmarks.hard.suite_a.corpus``):

- ``build``  write one row per tracked H artifact; ``expected_passed`` /
  ``expected_total`` come from re-validation in the pytest sandbox.
- ``check``  fast (default): re-extract every row and compare every pinned
  field; every tracked H artifact needs a row. ``--validate`` also re-runs the
  sandbox: fewer passed or another total is a violation, more passed is
  information. Exit 1 on any violation.

There is no ``update``: after an intended grader change, re-run ``build`` and
review the manifest diff.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from gpumod.benchmarks.coding.code_extraction import split_artifact_response
from gpumod.benchmarks.coding.grader_corpus import CorpusError, git_env, repo_root
from gpumod.benchmarks.coding.grading import normalizer_for
from gpumod.benchmarks.hard.suite_a.family import (
    AnswerFormat,
    SuiteAItem,
    TaskFamily,
    build_items,
    item_sha256,
)
from gpumod.benchmarks.hard.suite_a.run import SUITE_A_GRADER_VERSION, _extract
from gpumod.benchmarks.hard.suite_a.sandbox import HiddenTestRunner, PytestSandbox

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

MANIFEST_DEFAULT = Path("tests/fixtures/grader_corpus_suite_a.jsonl")
ITEMS_FILE = "items_A.json"
_VARIANT = re.compile(r"^v(\d{3,})$")
_RESPONSE = re.compile(r"^(H[1-5])_response\.txt$")


class SuiteACorpusRow(BaseModel):
    """One manifest row: a stored H artifact and what the grader makes of it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact: str  # repo-relative, git-tracked
    arm: str
    family_id: str
    variant: int
    seed: int
    item_sha256: str  # the regenerated item the row was graded against
    answer_format: AnswerFormat
    grader_version: str  # SUITE_A_GRADER_VERSION at build time
    extract_version: str  # fence-v2 | multifile-v1
    extract_rule: str
    fence_index: int | None
    fence_count: int
    files: dict[str, str]  # graded workspace (answer over base_files): path -> sha256
    rejected_paths: list[str]
    unlabelled: int
    duplicates: int
    answer_found: bool
    expected_passed: int  # hidden tests passed on re-validation
    expected_total: int  # declared hidden tests


@dataclass(frozen=True)
class ArtifactRef:
    """Where an H artifact sits."""

    bench: str  # path under docs/benchmarks, may be nested
    arm: str
    family_id: str
    variant: int


@dataclass(frozen=True)
class _Extraction:
    item: SuiteAItem
    files: dict[str, str]  # path -> source
    fields: dict[str, Any]  # the pinned extraction fields of a row


_PINNED = (
    "extract_version",
    "extract_rule",
    "fence_index",
    "fence_count",
    "files",
    "rejected_paths",
    "unlabelled",
    "duplicates",
    "answer_found",
)


# --------------------------------------------------------------------------- discovery


def parse_artifact(path: str) -> ArtifactRef | None:
    """Parse ``docs/benchmarks/<bench...>/hard/artifacts/<arm>/v<NNN>/H<n>_response.txt``."""
    parts = PurePosixPath(path).parts
    if len(parts) < 8 or parts[:2] != ("docs", "benchmarks"):
        return None
    if parts[-5:-3] != ("hard", "artifacts"):
        return None
    variant = _VARIANT.match(parts[-2])
    response = _RESPONSE.match(parts[-1])
    if variant is None or response is None:
        return None
    bench = "/".join(parts[2:-5])
    return ArtifactRef(bench, parts[-3], response.group(1), int(variant.group(1)))


def tracked_h_artifacts(root: Path) -> list[str]:
    """Git-tracked H artifact paths under ``docs/benchmarks``, sorted."""
    out = subprocess.run(
        ["git", "ls-files", "--", "docs/benchmarks"],  # noqa: S607 - resolved via PATH
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
        env=git_env(),
    )
    return sorted({p for p in out.stdout.splitlines() if parse_artifact(p) is not None})


# --------------------------------------------------------------------------- items


def _frozen_spec(root: Path, ref: ArtifactRef) -> tuple[int, str] | None:
    """``(seed, item_sha256)`` from the bench's items_A.json, ``None`` if it has none."""
    path = root / "docs" / "benchmarks" / ref.bench / ITEMS_FILE
    if not path.is_file():
        return None
    try:
        specs = json.loads(path.read_text())["items"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        msg = f"{path}: unreadable item set ({exc})"
        raise CorpusError(msg) from exc
    hits = {
        (int(s["seed"]), str(s["item_sha256"]))
        for s in specs
        if s.get("family") == ref.family_id and int(s.get("variant", -1)) == ref.variant
    }
    if len(hits) != 1:
        msg = (
            f"{path}: {len(hits)} entries for {ref.family_id} v{ref.variant} "
            f"in {ITEMS_FILE} (need exactly 1)"
        )
        raise CorpusError(msg)
    return hits.pop()


def _regenerate(
    family_id: str, variant: int, seed: int, families: Mapping[str, TaskFamily] | None
) -> SuiteAItem:
    try:
        return build_items(family_id, seed=seed, count=variant + 1, families=families)[variant]
    except ValueError as exc:
        raise CorpusError(f"{family_id} v{variant} seed {seed}: {exc}") from exc


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _extract_artifact(root: Path, artifact: str, arm: str, item: SuiteAItem) -> _Extraction:
    """Unwrap -> arm normalizer -> ``run._extract``: ``grade_response`` minus the sandbox."""
    reasoning, content = split_artifact_response((root / artifact).read_text(encoding="utf-8"))
    text = normalizer_for(arm).extract_answer(content, reasoning or None)
    files, version, prov, found = _extract(text, item)
    rejected = str(prov["rejected_paths"])
    fields: dict[str, Any] = {
        "extract_version": version,
        "extract_rule": prov["extract_rule"],
        "fence_index": prov["fence_index"],
        "fence_count": prov["fence_count"],
        "files": {p: _sha256(src) for p, src in sorted(files.items())},
        "rejected_paths": rejected.split(",") if rejected else [],
        "unlabelled": prov["unlabelled"],
        "duplicates": prov["duplicates"],
        "answer_found": found,
    }
    return _Extraction(item, files, fields)


def _validate(ext: _Extraction, sandbox: HiddenTestRunner) -> tuple[int, int]:
    result = sandbox.run(ext.files, ext.item.test_code, ext.item.test_names)
    return len(result.passed), len(ext.item.test_names)


# --------------------------------------------------------------------------- build


def _build_row(
    root: Path,
    artifact: str,
    *,
    sandbox: HiddenTestRunner,
    default_seed: int,
    families: Mapping[str, TaskFamily] | None,
) -> SuiteACorpusRow:
    ref = parse_artifact(artifact)
    assert ref is not None, artifact
    frozen = _frozen_spec(root, ref)
    seed = frozen[0] if frozen is not None else default_seed
    item = _regenerate(ref.family_id, ref.variant, seed, families)
    if frozen is not None and item_sha256(item) != frozen[1]:
        msg = (
            f"{artifact}: suite A item drift: regenerates to {item_sha256(item)}, "
            f"{ITEMS_FILE} froze {frozen[1]}"
        )
        raise CorpusError(msg)
    ext = _extract_artifact(root, artifact, ref.arm, item)
    passed, total = _validate(ext, sandbox)
    return SuiteACorpusRow(
        artifact=artifact,
        arm=ref.arm,
        family_id=ref.family_id,
        variant=ref.variant,
        seed=seed,
        item_sha256=item_sha256(item),
        answer_format=item.answer_format,
        grader_version=SUITE_A_GRADER_VERSION,
        expected_passed=passed,
        expected_total=total,
        **ext.fields,
    )


def build_manifest(
    root: Path,
    *,
    sandbox: HiddenTestRunner | None = None,
    default_seed: int = 0,
    families: Mapping[str, TaskFamily] | None = None,
    jobs: int = 4,
    note: Callable[[str], None] = print,
) -> list[SuiteACorpusRow]:
    """One row per tracked H artifact, expectations from the current grader + sandbox."""
    runner = sandbox if sandbox is not None else PytestSandbox()
    artifacts = tracked_h_artifacts(root)
    if not artifacts:
        msg = "no tracked H artifacts under docs/benchmarks/**/hard/artifacts"
        raise CorpusError(msg)
    note(f"build: {len(artifacts)} tracked H artifacts")

    def one(artifact: str) -> SuiteACorpusRow:
        return _build_row(
            root, artifact, sandbox=runner, default_seed=default_seed, families=families
        )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(one, artifacts))
    return sorted(rows, key=lambda r: r.artifact)


# --------------------------------------------------------------------------- manifest io


def load_manifest(path: Path) -> list[SuiteACorpusRow]:
    lines = path.read_text().splitlines()
    rows = [SuiteACorpusRow.model_validate_json(line) for line in lines if line.strip()]
    if not rows:
        msg = f"{path}: empty manifest"
        raise CorpusError(msg)
    return rows


def save_manifest(path: Path, rows: Sequence[SuiteACorpusRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: r.artifact)
    path.write_text("".join(r.model_dump_json() + "\n" for r in ordered))


# --------------------------------------------------------------------------- check


def _extraction_problem(
    root: Path, row: SuiteACorpusRow, families: Mapping[str, TaskFamily] | None
) -> str | _Extraction:
    """Re-extract one row: the violation text, or the fresh extraction when it matches."""
    name = row.artifact
    if row.grader_version != SUITE_A_GRADER_VERSION:
        return f"{name}: grader_version {row.grader_version} != {SUITE_A_GRADER_VERSION}"
    if not (root / name).is_file():
        return f"{name}: artifact missing"
    try:
        item = _regenerate(row.family_id, row.variant, row.seed, families)
        if item_sha256(item) != row.item_sha256:
            return f"{name}: suite A item drift ({row.item_sha256} -> {item_sha256(item)})"
        ext = _extract_artifact(root, name, row.arm, item)
    except Exception as exc:  # report, never crash the sweep
        return f"{name}: grader error {type(exc).__name__}: {exc}"
    pinned = row.model_dump(include=set(_PINNED))
    changed = sorted(k for k in _PINNED if pinned[k] != ext.fields[k])
    if changed:
        return f"{name}: extraction changed ({', '.join(changed)})"
    return ext


def _validation_problem(
    row: SuiteACorpusRow,
    ext: _Extraction,
    sandbox: HiddenTestRunner,
    note: Callable[[str], None],
) -> str | None:
    """Re-run the sandbox: fewer passed / another total is a violation, more is information."""
    passed, total = _validate(ext, sandbox)
    if total != row.expected_total:
        return f"{row.artifact}: hidden test total {row.expected_total} -> {total}"
    if passed < row.expected_passed:
        return f"{row.artifact}: passed {row.expected_passed} -> {passed}/{total}"
    if passed > row.expected_passed:
        note(
            f"check: {row.artifact}: passed {row.expected_passed} -> {passed}/{total} "
            "(information)"
        )
    return None


def check_manifest(
    root: Path,
    rows: Sequence[SuiteACorpusRow],
    *,
    validate: bool = False,
    sandbox: HiddenTestRunner | None = None,
    families: Mapping[str, TaskFamily] | None = None,
    jobs: int = 4,
    note: Callable[[str], None] = print,
) -> int:
    """Re-extract (and with ``validate`` re-run) every row; return the violation count."""
    runner = sandbox if sandbox is not None else PytestSandbox()
    listed = {r.artifact for r in rows}
    problems = [
        f"{a}: tracked H artifact not in the manifest (re-run build)"
        for a in tracked_h_artifacts(root)
        if a not in listed
    ]

    def one(row: SuiteACorpusRow) -> str | None:
        found = _extraction_problem(root, row, families)
        if isinstance(found, str):
            return found
        return _validation_problem(row, found, runner, note) if validate else None

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        problems += [p for p in pool.map(one, rows) if p is not None]
    for problem in problems:
        note(f"check: {problem}")
    return len(problems)


# --------------------------------------------------------------------------- cli


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="suite_a.corpus", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    manifest_help = f"manifest path (default {MANIFEST_DEFAULT})"

    p_build = sub.add_parser("build", help="write one row per tracked H artifact")
    p_build.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT, help=manifest_help)
    p_build.add_argument("--seed", type=int, default=0, help="seed when a bench has no items_A")
    p_build.add_argument("--jobs", type=int, default=4)

    p_check = sub.add_parser("check", help="re-extract every row; exit 1 on any violation")
    p_check.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT, help=manifest_help)
    p_check.add_argument("--validate", action="store_true", help="also re-run the sandbox")
    p_check.add_argument("--jobs", type=int, default=4)

    args = parser.parse_args(argv)
    root = repo_root()
    try:
        if args.cmd == "build":
            rows = build_manifest(root, default_seed=args.seed, jobs=args.jobs)
            save_manifest(args.manifest, rows)
            print(f"wrote {args.manifest} ({len(rows)} rows)")  # noqa: T201
            return 0
        rows = load_manifest(args.manifest)
        violations = check_manifest(root, rows, validate=args.validate, jobs=args.jobs)
        print(f"check: {len(rows)} rows, {violations} violation(s)")  # noqa: T201
        return 1 if violations else 0
    except CorpusError as exc:
        print(f"error: {exc}")  # noqa: T201
        return 1


if __name__ == "__main__":
    sys.exit(main())
