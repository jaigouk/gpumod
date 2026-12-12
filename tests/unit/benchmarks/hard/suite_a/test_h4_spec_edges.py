"""Family H4: TTL + LRU size + pinning cache, spec edge cases (gpumod-zuxw.3)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks.hard.suite_a import FAMILIES, build_items
from gpumod.benchmarks.hard.suite_a.family import declared_test_names
from gpumod.benchmarks.hard.suite_a.h4_spec_edges import H4SpecEdges
from gpumod.benchmarks.hard.suite_a.run import grade_response, render_answer
from gpumod.benchmarks.hard.suite_a.sandbox import PytestSandbox
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer

if TYPE_CHECKING:
    from gpumod.benchmarks.hard.suite_a.family import SuiteAItem

ITEMS = build_items("H4", seed=0)
FAMILY = FAMILIES["H4"]


def _first_with_flag(flag: bool) -> int:
    return next(i.variant for i in ITEMS if i.params["pinned_expire"] is flag)


REFERENCE_VARIANTS = sorted({0, 1, 23, _first_with_flag(True), _first_with_flag(False)})


def _score(item: SuiteAItem, files: dict[str, str]) -> float:
    grade = grade_response(
        render_answer(item, files),
        "",
        item,
        sandbox=PytestSandbox(),
        normalizer=CodeAnswerNormalizer(),
    )
    return grade.score


def _rules_per_test(test_code: str) -> dict[str, set[str]]:
    """``test name -> rule ids`` from the ``# rule:`` comment under each hidden test."""
    out: dict[str, set[str]] = {}
    for match in re.finditer(
        r"^def (test_\w+)\(\):\n    # rules?: ([R0-9, ]+)$", test_code, re.MULTILINE
    ):
        out[match.group(1)] = {r.strip() for r in match.group(2).split(",")}
    return out


def test_h4_registered_single_file() -> None:
    assert isinstance(FAMILY, H4SpecEdges)
    assert FAMILY.family_id == "H4"
    assert FAMILY.answer_format == "single"
    assert len(ITEMS) == 24


@pytest.mark.parametrize("variant", REFERENCE_VARIANTS)
def test_h4_reference_scores_one(variant: int) -> None:
    item = ITEMS[variant]
    assert _score(item, FAMILY.reference_solution(item)) == 1.0


@pytest.mark.parametrize("variant", [0, 1, 23])
def test_h4_stub_scores_zero(variant: int) -> None:
    item = ITEMS[variant]
    assert _score(item, FAMILY.stub_solution(item)) == 0.0


def test_h4_variants_deterministic_per_seed() -> None:
    assert build_items("H4", seed=0) == ITEMS
    other = build_items("H4", seed=1)
    assert other != ITEMS
    assert [i.params for i in other] != [i.params for i in ITEMS]


def test_h4_variants_cover_both_pinned_expire_values() -> None:
    assert {i.params["pinned_expire"] for i in ITEMS} == {True, False}
    assert {i.params["capacity"] for i in ITEMS} == {2, 3, 4}
    assert {i.params["ttl"] for i in ITEMS} == {5, 10, 30}
    for key in ("class_name", "error_name"):
        assert len({i.params[key] for i in ITEMS}) > 1, key
    # The difficulty knob is fixed: every variant has the same 10 hidden tests.
    names = {i.test_names for i in ITEMS}
    assert len(names) == 1
    assert len(next(iter(names))) == 10


def test_h4_prompt_states_every_spec_rule_but_no_test_names() -> None:
    for item in ITEMS:
        prompt = item.prompt
        assert "test_" not in prompt
        assert not [n for n in item.test_names if n in prompt]
        stated = set(re.findall(r"^- (R\d+) \(", prompt, re.MULTILINE))
        assert stated == {f"R{n}" for n in range(1, 11)}, stated
        mapping = _rules_per_test(item.test_code)
        # Every hidden test is derived from at least one stated rule.
        assert set(mapping) == set(declared_test_names(item.test_code))
        for name, rules in mapping.items():
            assert rules, name
            assert rules <= stated, (name, rules - stated)
        # The rules the tests lean on hardest are spelled out verbatim.
        assert "clock() - w >= ttl" in prompt
        assert "does NOT refresh" in prompt
        assert "least recently used UNPINNED" in prompt
        assert "KeyError" in prompt
        assert "ValueError" in prompt
        assert f"raises `{item.params['error_name']}`" in prompt
        assert "leaves the cache unchanged" in prompt
        if item.params["pinned_expire"]:
            assert "pinned entries expire exactly like unpinned entries" in prompt
        else:
            assert "pinned entries never expire while pinned" in prompt


def test_h4_prompt_has_exactly_one_usage_example() -> None:
    for item in ITEMS:
        assert item.prompt.count("Usage example") == 1
        assert item.prompt.rstrip().endswith("Do not include tests.")
        assert str(item.params["class_name"]) in item.prompt
        assert str(item.params["error_name"]) in item.prompt
