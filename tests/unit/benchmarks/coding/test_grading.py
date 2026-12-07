"""Unit tests for the single grading path (gpumod-n40t.3)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from gpumod.benchmarks.coding import grading
from gpumod.benchmarks.coding.code_extraction import extract_with_provenance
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


def test_grade_level_v1_registry_rule_is_provenance_v1() -> None:
    # The registry's fence-v1 entry must produce the v1 extraction itself.
    level = get_level(1)
    seen: list[str] = []
    response = "```python\nx = 1\n```\n```python\ny = 2\n```\n"
    grade = grade_level(
        response,
        "",
        level=level,
        normalizer=CodeAnswerNormalizer(),
        validator=FakeValidator(seen),
        grader_version="fence-v1",
    )
    assert grade.extraction == extract_with_provenance(
        grading.normalizer_for("x").extract_answer(response, None)
    )


def test_grader_version_is_fence_v2() -> None:
    # gpumod-n40t.4: the default rule is the last self-contained answer fence.
    assert GRADER_VERSION == "fence-v2"


def test_rules_has_v1_and_v2() -> None:
    assert set(grading.RULES) == {"fence-v1", "fence-v2"}


def test_grade_level_v1_still_selectable() -> None:
    # fence-v1 stays registered and byte-identical: the longest parsing fence.
    level = get_level(1)
    seen: list[str] = []
    response = "```python\nx = 1\n```\n```python\nclass JobQueue:\n    pass\n```\n"
    grade = grade_level(
        response,
        "",
        level=level,
        normalizer=CodeAnswerNormalizer(),
        validator=FakeValidator(seen),
        grader_version="fence-v1",
    )
    assert grade.grader_version == "fence-v1"
    assert grade.extraction.rule == "longest_parsing"
    assert grade.code == "class JobQueue:\n    pass"


def test_grade_level_default_uses_v2() -> None:
    level = get_level(1)
    seen: list[str] = []
    # Draft first, self-contained final answer last -> v2 picks the LAST fence.
    response = (
        "```python\nclass JobQueue:\n    def a(self):\n        return 1\n```\n"
        "```python\nclass JobQueue:\n    def b(self):\n        return 2\n```\n"
    )
    grade = grade_level(
        response,
        "",
        level=level,
        normalizer=CodeAnswerNormalizer(),
        validator=FakeValidator(seen),
    )
    assert grade.grader_version == GRADER_VERSION
    assert grade.extraction.rule == "final_self_contained"
    assert grade.extraction.fence_index == 1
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
