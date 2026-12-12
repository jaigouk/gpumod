"""Family H2: incremental quoted-record parser (gpumod-qui4, Design 6)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks.hard.suite_a import FAMILIES, build_items
from gpumod.benchmarks.hard.suite_a.h2_parsing import H2Parsing
from gpumod.benchmarks.hard.suite_a.run import grade_response, render_answer
from gpumod.benchmarks.hard.suite_a.sandbox import PytestSandbox
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer

if TYPE_CHECKING:
    from gpumod.benchmarks.hard.suite_a.family import SuiteAItem

ITEMS = build_items("H2", seed=0)
FAMILY = FAMILIES["H2"]


def _score(item: SuiteAItem, files: dict[str, str]) -> float:
    grade = grade_response(
        render_answer(item, files),
        "",
        item,
        sandbox=PytestSandbox(),
        normalizer=CodeAnswerNormalizer(),
    )
    return grade.score


def test_h2_registered_single_file() -> None:
    assert isinstance(FAMILY, H2Parsing)
    assert FAMILY.family_id == "H2"
    assert FAMILY.answer_format == "single"
    assert len(ITEMS) == 24


@pytest.mark.parametrize("variant", [0, 1, 23])
def test_h2_reference_scores_one(variant: int) -> None:
    item = ITEMS[variant]
    assert _score(item, FAMILY.reference_solution(item)) == 1.0


@pytest.mark.parametrize("variant", [0, 1, 23])
def test_h2_stub_scores_zero(variant: int) -> None:
    item = ITEMS[variant]
    assert _score(item, FAMILY.stub_solution(item)) == 0.0


def test_h2_variants_deterministic_per_seed() -> None:
    assert build_items("H2", seed=0) == ITEMS
    other = build_items("H2", seed=1)
    assert other != ITEMS
    assert [i.params for i in other] != [i.params for i in ITEMS]


def test_h2_variants_vary_params_not_test_count() -> None:
    for key in ("sep", "quote", "escape", "terminator", "class_name", "error_name"):
        assert len({i.params[key] for i in ITEMS}) > 1, key
    assert {len(i.test_names) for i in ITEMS} == {9}
    assert {i.params["sep"] for i in ITEMS} <= {",", ";", "|", "\t"}
    assert {i.params["quote"] for i in ITEMS} <= {'"', "'"}
    assert {i.params["escape"] for i in ITEMS} <= {"double", "backslash"}
    assert {i.params["terminator"] for i in ITEMS} <= {"\n", "\r\n"}


def test_h2_prompt_has_no_hidden_test_names() -> None:
    for item in ITEMS:
        assert not [n for n in item.test_names if n in item.prompt]
        assert "test_" not in item.prompt


def test_h2_prompt_has_exactly_one_usage_example() -> None:
    for item in ITEMS:
        assert item.prompt.count("Usage example") == 1
        assert item.prompt.rstrip().endswith("Do not include tests.")
        assert str(item.params["class_name"]) in item.prompt
        assert str(item.params["error_name"]) in item.prompt
