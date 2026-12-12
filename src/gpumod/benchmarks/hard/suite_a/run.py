"""Suite A grading, ``run_item`` and the offline family selftest (gpumod-qui4, Design 4).

Per-item score = hidden tests passed / declared hidden tests. Single-file
families are graded under the pinned ``fence-v2`` rule (looked up in
``coding.grading.RULES``, never following a future default bump); multi-file
families under ``multifile-v1`` (:mod:`gpumod.benchmarks.hard.multifile`).

Failure split (E1): ``ConnectionError`` from the client is an infrastructure
failure and propagates (no record; the key shows as missing, never imputed).
A generation ``TimeoutError``, an answer with nothing extractable and a
solution that times out are model failures: a record with ``error`` set.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gpumod.benchmarks.coding import grading
from gpumod.benchmarks.hard.multifile import GRADER_VERSION as MULTIFILE_GRADER_VERSION
from gpumod.benchmarks.hard.multifile import extract_files
from gpumod.benchmarks.hard.results import HardItemResult
from gpumod.benchmarks.hard.suite_a.family import (
    DEFAULT_VARIANTS,
    SINGLE_FILE,
    SuiteAItem,
    TaskFamily,
    build_family_items,
    item_sha256,
    render_files,
    resolve_family,
)
from gpumod.benchmarks.hard.suite_a.sandbox import (
    HiddenTestRunner,
    PytestSandbox,
    SandboxResult,
)
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer, ResponseNormalizer

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from gpumod.benchmarks.coding.runner import LLMClient

SINGLE_FILE_GRADER_VERSION = "fence-v2"  # pinned
SUITE_A_GRADER_VERSION = f"{SINGLE_FILE_GRADER_VERSION}+{MULTIFILE_GRADER_VERSION}"
NO_ANSWER = "no extractable answer"
GENERATION_TIMEOUT = "generation timeout"
SOLUTION_TIMEOUT = "solution run timeout"
_TIMING_KEYS = ("prompt_tokens", "generated_tokens", "prompt_ms", "generation_ms")

MetaValue = str | int | float | bool | None


@dataclass(frozen=True)
class SuiteAGrade:
    """One graded answer: score, the sandbox run and the extraction provenance."""

    score: float
    sandbox: SandboxResult
    grader_version: str
    extraction: dict[str, Any]  # scalar provenance, merged into HardItemResult.meta
    answer_found: bool  # extraction yielded code / at least one file


def paired_key_for(item: SuiteAItem) -> tuple[str, str]:
    """The ONLY place a suite A paired key is built: ``(family, str(variant))``."""
    return (item.family_id, str(item.variant))


def render_answer(item: SuiteAItem, files: Mapping[str, str]) -> str:
    """Canonical answer text for ``files`` in the item's answer format."""
    return render_files(item.answer_format, files)


def _extract(text: str, item: SuiteAItem) -> tuple[dict[str, str], str, dict[str, Any], bool]:
    """``(workspace files, grader_version, provenance, answer_found)``."""
    if item.answer_format == "single":
        rule = grading.RULES[SINGLE_FILE_GRADER_VERSION]
        ext = rule(text, grading.required_names(item.test_code))
        prov: dict[str, Any] = {
            "extract_rule": ext.rule,
            "fence_index": ext.fence_index,
            "fence_count": ext.fence_count,
            "rejected_paths": "",
            "unlabelled": 0,
            "duplicates": 0,
        }
        return {SINGLE_FILE: ext.code}, SINGLE_FILE_GRADER_VERSION, prov, bool(ext.code.strip())
    multi = extract_files(text, frozenset(item.allowed_paths))
    prov = {
        "extract_rule": "path_labelled",
        "fence_index": None,
        "fence_count": multi.fence_count,
        "rejected_paths": ",".join(multi.rejected),
        "unlabelled": multi.unlabelled,
        "duplicates": multi.duplicates,
    }
    workspace = {**item.base_files, **multi.files}
    return workspace, multi.grader_version, prov, bool(multi.files)


def grade_response(
    content: str,
    reasoning: str,
    item: SuiteAItem,
    *,
    sandbox: HiddenTestRunner,
    normalizer: ResponseNormalizer,
) -> SuiteAGrade:
    """Normalise -> extract -> run hidden tests. Blocking (spawns pytest)."""
    text = normalizer.extract_answer(content, reasoning or None)
    files, version, prov, found = _extract(text, item)
    result = sandbox.run(files, item.test_code, item.test_names)
    return SuiteAGrade(
        score=result.score,
        sandbox=result,
        grader_version=version,
        extraction=prov,
        answer_found=found,
    )


def _base_meta(item: SuiteAItem) -> dict[str, MetaValue]:
    return {
        "family": item.family_id,
        "variant": item.variant,
        "seed": item.seed,
        "suite_version": item.suite_version,
        "item_sha256": item_sha256(item),
        "answer_format": item.answer_format,
        "grader_version": (
            SINGLE_FILE_GRADER_VERSION
            if item.answer_format == "single"
            else MULTIFILE_GRADER_VERSION
        ),
    }


def _timing_meta(client: object) -> dict[str, MetaValue]:
    timing = getattr(client, "last_timing", None)
    if not isinstance(timing, dict):
        return {}
    out: dict[str, MetaValue] = {}
    for key in _TIMING_KEYS:
        value = timing.get(key)
        if value is None or isinstance(value, int | float):
            out[key] = value
    return out


def _artifact_text(content: str, reasoning: str) -> str:
    """The coding runner's artifact wrapper (inverted by ``split_artifact_response``)."""
    if reasoning:
        return (
            f"<reasoning_content>\n{reasoning}\n</reasoning_content>\n\n"
            f"<content>\n{content}\n</content>"
        )
    return content


def _write_artifact(artifact_dir: Path, item: SuiteAItem, content: str, reasoning: str) -> None:
    target = artifact_dir / f"v{item.variant:03d}" / f"{item.family_id}_response.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_artifact_text(content, reasoning), encoding="utf-8")


def _grade_error(grade: SuiteAGrade) -> str | None:
    if not grade.answer_found:
        return NO_ANSWER
    if grade.sandbox.error == "run timeout":
        return SOLUTION_TIMEOUT
    if grade.sandbox.error is not None:
        return f"sandbox: {grade.sandbox.error}"
    return None


async def run_item(
    client: LLMClient,
    item: SuiteAItem,
    *,
    sampler: Mapping[str, Any] | None = None,
    sandbox: HiddenTestRunner | None = None,
    normalizer: ResponseNormalizer | None = None,
    artifact_dir: Path | None = None,
) -> HardItemResult:
    """Generate one answer for ``item`` and grade it into an E1 ``HardItemResult``."""
    runner = sandbox if sandbox is not None else PytestSandbox()
    norm = normalizer if normalizer is not None else CodeAnswerNormalizer()
    total = len(item.test_names)
    key = paired_key_for(item)
    meta = _base_meta(item)
    start = time.perf_counter()
    try:
        content = await client.generate(item.prompt, **(sampler or {}))
    except TimeoutError:
        return HardItemResult(
            suite="A",
            key=key,
            score=0.0,
            passed=0,
            total=total,
            duration_s=time.perf_counter() - start,
            error=GENERATION_TIMEOUT,
            meta=meta,
        )
    reasoning = getattr(client, "last_reasoning_content", "") or ""
    meta.update(_timing_meta(client))
    if artifact_dir is not None:
        _write_artifact(artifact_dir, item, content, reasoning)
    grade = await asyncio.to_thread(
        grade_response, content, reasoning, item, sandbox=runner, normalizer=norm
    )
    passed = len(grade.sandbox.passed)
    meta.update(grade.extraction)
    meta.update(
        {
            "grader_version": grade.grader_version,
            "failed_tests": ",".join(grade.sandbox.failed),
            "sandbox_error": grade.sandbox.error,
            "per_test_timeout": grade.sandbox.per_test_timeout,
        }
    )
    return HardItemResult(
        suite="A",
        key=key,
        score=passed / total,
        passed=passed,
        total=total,
        duration_s=time.perf_counter() - start,
        error=_grade_error(grade),
        meta=meta,
    )


def _score(item: SuiteAItem, files: Mapping[str, str], sandbox: HiddenTestRunner) -> float:
    grade = grade_response(
        render_answer(item, files), "", item, sandbox=sandbox, normalizer=CodeAnswerNormalizer()
    )
    return grade.score


def selftest(
    family_id: str,
    *,
    seed: int = 0,
    count: int = DEFAULT_VARIANTS,
    families: Mapping[str, TaskFamily] | None = None,
    sandbox: HiddenTestRunner | None = None,
) -> int:
    """Grade reference and stub of every variant through the full path.

    Returns 0 iff every reference scores 1.0 and every stub 0.0.
    """
    family = resolve_family(family_id, families)
    runner = sandbox if sandbox is not None else PytestSandbox()
    items = build_family_items(family, seed=seed, count=count)
    ref_ok = stub_ok = 0
    for item in items:
        ref = _score(item, family.reference_solution(item), runner)
        stub = _score(item, family.stub_solution(item), runner)
        ref_ok += ref == 1.0
        stub_ok += stub == 0.0
        if ref != 1.0 or stub != 0.0:
            print(f"{family_id} v{item.variant:03d}: reference={ref:.3f} stub={stub:.3f}")  # noqa: T201
    n = len(items)
    print(f"{family_id} selftest: {ref_ok}/{n} reference=1.0, {stub_ok}/{n} stub=0.0")  # noqa: T201
    return 0 if ref_ok == stub_ok == n else 1
