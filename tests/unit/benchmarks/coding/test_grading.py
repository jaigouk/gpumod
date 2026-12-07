"""Unit tests for the single grading path (gpumod-n40t.3)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from gpumod.benchmarks.coding import grading
from gpumod.benchmarks.coding.grading import (
    GRADER_VERSION,
    Grade,
    grade_artifact,
    grade_level,
    normalizer_for,
    required_names,
)
from gpumod.benchmarks.coding.levels import ValidationResult, get_level
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer


@dataclass
class FakeValidator:
    """Records the code it was handed; always passes."""

    seen: list[str]

    def validate(self, code: str, test_code: str) -> ValidationResult:
        self.seen.append(code)
        return ValidationResult(passed=True, pass_rate=1.0, tests_passed=1, tests_total=1)


def test_required_names_from_solution_imports() -> None:
    test_code = "from solution import JobQueue, Worker\nfrom queue import Queue\n"
    assert required_names(test_code) == {"JobQueue", "Worker"}


def test_required_names_ignores_other_imports() -> None:
    test_code = "import os\nfrom solution import *\nfrom other import Thing\n"
    assert required_names(test_code) == set()  # star import contributes nothing


def test_grade_level_uses_normalizer_then_extraction() -> None:
    # The response path: normalizer extracts the answer, the extractor pulls the
    # code, the validator sees exactly the extracted code.
    level = get_level(1)
    seen: list[str] = []
    grade = grade_level(
        "```python\nclass JobQueue:\n    pass\n```",
        "",
        level=level,
        normalizer=CodeAnswerNormalizer(),
        validator=FakeValidator(seen),
    )
    assert isinstance(grade, Grade)
    assert grade.code == "class JobQueue:\n    pass"
    assert seen == [grade.code]
    assert grade.extraction.rule == "first_python"


def test_grade_artifact_unwraps_wrapper() -> None:
    level = get_level(1)
    seen: list[str] = []
    wrapped = (
        "<reasoning_content>\nreasoning text\n</reasoning_content>\n\n"
        "<content>\n```python\nx = 1\n```\n</content>"
    )
    grade = grade_artifact(
        wrapped, level=level, normalizer=CodeAnswerNormalizer(), validator=FakeValidator(seen)
    )
    assert grade.code == "x = 1"


def test_provenance_dict_keys() -> None:
    level = get_level(1)
    grade = grade_artifact(
        "```python\nx = 1\n```\n```python\ny = 2\n```\n",
        level=level,
        normalizer=CodeAnswerNormalizer(),
        validator=FakeValidator([]),
    )
    assert set(grade.provenance) == {
        "grader_version",
        "rule",
        "fence_index",
        "fence_count",
    }
    assert grade.provenance["grader_version"] == GRADER_VERSION


def test_grader_version_is_fence_v1() -> None:
    assert GRADER_VERSION == "fence-v1"


def test_rules_registry_selects_version() -> None:
    assert set(grading.RULES) == {"fence-v1"}
    level = get_level(1)
    seen: list[str] = []
    grade = grade_level(
        "```python\nx = 1\n```\n",
        "",
        level=level,
        normalizer=CodeAnswerNormalizer(),
        validator=FakeValidator(seen),
        grader_version="fence-v1",
    )
    assert grade.grader_version == "fence-v1"


def test_unknown_grader_version_raises() -> None:
    level = get_level(1)
    with pytest.raises(ValueError, match="unknown grader_version"):
        grade_level(
            "x = 1",
            "",
            level=level,
            normalizer=CodeAnswerNormalizer(),
            validator=FakeValidator([]),
            grader_version="fence-v9",
        )


def test_normalizer_for_defaults_to_code_answer() -> None:
    assert isinstance(normalizer_for("qwen38-27b-pi-q4xl-mtp-nb"), CodeAnswerNormalizer)
    assert isinstance(normalizer_for("not-a-registry-id"), CodeAnswerNormalizer)
