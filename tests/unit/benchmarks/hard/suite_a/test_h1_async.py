"""Family H1: async rate-limited fetcher (gpumod-zuxw.1)."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks.hard.suite_a import FAMILIES, build_items
from gpumod.benchmarks.hard.suite_a.h1_async import H1Async
from gpumod.benchmarks.hard.suite_a.run import grade_response, render_answer
from gpumod.benchmarks.hard.suite_a.sandbox import PytestSandbox
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer

if TYPE_CHECKING:
    from gpumod.benchmarks.hard.suite_a.family import SuiteAItem

ITEMS = build_items("H1", seed=0)
FAMILY = FAMILIES["H1"]
_WALL_CLOCK_NAMES = {"perf_counter", "monotonic", "time", "perf_counter_ns", "monotonic_ns"}


def _score(item: SuiteAItem, files: dict[str, str]) -> float:
    grade = grade_response(
        render_answer(item, files),
        "",
        item,
        sandbox=PytestSandbox(),
        normalizer=CodeAnswerNormalizer(),
    )
    return grade.score


def test_h1_registered_single_file() -> None:
    assert isinstance(FAMILY, H1Async)
    assert FAMILY.family_id == "H1"
    assert FAMILY.answer_format == "single"
    assert len(ITEMS) == 24


@pytest.mark.parametrize("variant", [0, 1, 23])
def test_h1_reference_scores_one(variant: int) -> None:
    item = ITEMS[variant]
    assert _score(item, FAMILY.reference_solution(item)) == 1.0


@pytest.mark.parametrize("variant", [0, 1, 23])
def test_h1_stub_scores_zero(variant: int) -> None:
    item = ITEMS[variant]
    assert _score(item, FAMILY.stub_solution(item)) == 0.0


def test_h1_variants_deterministic_per_seed() -> None:
    assert build_items("H1", seed=0) == ITEMS
    other = build_items("H1", seed=1)
    assert other != ITEMS
    assert [i.params for i in other] != [i.params for i in ITEMS]


def test_h1_variants_vary_params_not_test_count() -> None:
    for key in (
        "class_name",
        "method_name",
        "error_name",
        "rate",
        "burst",
        "max_concurrency",
        "timeout",
    ):
        assert len({i.params[key] for i in ITEMS}) > 1, key
    assert {len(i.test_names) for i in ITEMS} == {9}
    assert {i.params["rate"] for i in ITEMS} <= {2, 4, 5, 10}
    assert {i.params["burst"] for i in ITEMS} <= {1, 2, 3}
    assert {i.params["max_concurrency"] for i in ITEMS} <= {1, 2, 3}
    assert {i.params["timeout"] for i in ITEMS} <= {0.05, 0.1}
    # the difficulty knob is fixed: 3 interacting limits + cancellation in every variant
    assert {i.params["limits"] for i in ITEMS} == {3}


def test_h1_prompt_has_no_hidden_test_names() -> None:
    for item in ITEMS:
        assert not [n for n in item.test_names if n in item.prompt]
        assert "test_" not in item.prompt


def test_h1_prompt_has_exactly_one_usage_example() -> None:
    for item in ITEMS:
        assert item.prompt.count("Usage example") == 1
        assert item.prompt.rstrip().endswith("Do not include tests.")
        for key in ("class_name", "method_name", "error_name"):
            assert str(item.params[key]) in item.prompt, key


def test_h1_hidden_tests_use_no_pytest_asyncio_marker() -> None:
    for item in ITEMS:
        tree = ast.parse(item.test_code)
        assert "pytest.mark.asyncio" not in item.test_code
        assert "pytest_asyncio" not in item.test_code
        tests = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name.startswith("test_")
        ]
        assert len(tests) == 9
        assert not [n.name for n in tests if isinstance(n, ast.AsyncFunctionDef)]
        for node in tests[:-1]:  # the last one checks the (synchronous) constructor only
            segment = ast.get_source_segment(item.test_code, node) or ""
            assert "asyncio.run(" in segment, node.name


def _mentions_wall_clock(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Attribute)
            and sub.attr in _WALL_CLOCK_NAMES
            and isinstance(sub.value, ast.Name)
            and sub.value.id in {"time", "loop"}
        ):
            return True
        if isinstance(sub, ast.Name) and sub.id in {"perf_counter", "time"}:
            return True
    return False


def test_h1_hidden_tests_assert_no_wall_time_upper_bound() -> None:
    for item in ITEMS:
        tree = ast.parse(item.test_code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                modules = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                assert "time" not in modules, item.variant
            if isinstance(node, ast.Compare) and any(
                isinstance(op, ast.Lt | ast.LtE | ast.Gt | ast.GtE) for op in node.ops
            ):
                assert not _mentions_wall_clock(node), ast.unparse(node)
