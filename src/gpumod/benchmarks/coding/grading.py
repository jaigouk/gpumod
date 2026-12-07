"""Single grading path for the coding suite (gpumod-n40t.3; current rule fence-v2).

One function composes normalise -> extract -> validate for the runner, the
rescore tool, the regression corpus and (R3b) triage. Every grade records
*which* fence it graded, and the version of the extraction rule it used, so a
rule change can never silently re-grade history: registered versions stay
selectable, and the corpus (``grader_corpus``) pins each version's behaviour.

R3a built the single path and pinned ``fence-v1``; R3b registered
``fence-v2`` (the last self-contained answer fence) and bumped the default.
Both versions stay selectable; the corpus (``grader_corpus``) pins each one's
behaviour.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from gpumod.benchmarks.coding.code_extraction import (
    Extraction,
    extract_v2_with_provenance,
    extract_with_provenance,
    split_artifact_response,
)
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer, ResponseNormalizer

if TYPE_CHECKING:
    from gpumod.benchmarks.coding.levels import LevelDefinition, ValidationResult

GRADER_VERSION = "fence-v2"  # gpumod-n40t.4: the last self-contained answer fence

ExtractFn = Callable[[str, frozenset[str]], Extraction]
#: version -> extraction rule. Every registered version stays selectable, so
#: old benches can be re-graded under the rule they were run with.
RULES: Mapping[str, ExtractFn] = {
    "fence-v1": lambda text, _names: extract_with_provenance(text),
    "fence-v2": extract_v2_with_provenance,
}


class Validator(Protocol):
    def validate(self, code: str, test_code: str) -> ValidationResult: ...


@dataclass(frozen=True)
class Grade:
    code: str
    validation: ValidationResult
    extraction: Extraction
    grader_version: str

    @property
    def provenance(self) -> dict[str, Any]:
        return {
            "grader_version": self.grader_version,
            "rule": self.extraction.rule,
            "fence_index": self.extraction.fence_index,
            "fence_count": self.extraction.fence_count,
        }


def required_names(test_code: str) -> frozenset[str]:
    """The names the level's tests import ``from solution`` (v2 rule's input)."""
    names: set[str] = set()
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return frozenset()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "solution":
            names.update(alias.name for alias in node.names if alias.name != "*")
    return frozenset(names)


def grade_level(
    content: str,
    reasoning: str,
    *,
    level: LevelDefinition,
    normalizer: ResponseNormalizer,
    validator: Validator,
    grader_version: str = GRADER_VERSION,
) -> Grade:
    """Normalise, extract and validate one level answer under ``grader_version``.

    ``reasoning`` is treated as absent when it is ``""`` (the normalizer
    contract, gpumod-hs69.33). Unknown ``grader_version`` raises: grading
    under an unregistered rule is never silent.
    """
    rule = RULES.get(grader_version)
    if rule is None:
        msg = f"unknown grader_version {grader_version!r}; registered: {sorted(RULES)}"
        raise ValueError(msg)
    extract_source = normalizer.extract_answer(content, reasoning or None)
    extraction = rule(extract_source, required_names(level.test_code))
    validation = validator.validate(extraction.code, level.test_code)
    return Grade(
        code=extraction.code,
        validation=validation,
        extraction=extraction,
        grader_version=grader_version,
    )


def grade_artifact(
    artifact_text: str,
    *,
    level: LevelDefinition,
    normalizer: ResponseNormalizer,
    validator: Validator,
    grader_version: str = GRADER_VERSION,
) -> Grade:
    """Grade a stored artifact (the runner's tagged wrapper), not a raw response."""
    reasoning, content = split_artifact_response(artifact_text)
    return grade_level(
        content,
        reasoning,
        level=level,
        normalizer=normalizer,
        validator=validator,
        grader_version=grader_version,
    )


def normalizer_for(model_id: str) -> ResponseNormalizer:
    """The arm's normalizer, or the default ``CodeAnswerNormalizer``."""
    from gpumod.benchmarks.model_registry import REGISTRY

    spec = REGISTRY.get(model_id)
    if spec is not None and spec.normalizer is not None:
        return spec.normalizer
    return CodeAnswerNormalizer()


__all__ = [
    "GRADER_VERSION",
    "RULES",
    "Grade",
    "Validator",
    "grade_artifact",
    "grade_level",
    "normalizer_for",
    "required_names",
]
