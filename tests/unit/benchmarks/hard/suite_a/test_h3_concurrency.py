"""Family H3: concurrency fix in a 3-module package, multifile-v1 answer (gpumod-zuxw.2)."""

from __future__ import annotations

import ast
import asyncio
from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks.hard.suite_a import FAMILIES, build_items, run_item
from gpumod.benchmarks.hard.suite_a.family import render_files
from gpumod.benchmarks.hard.suite_a.h3_concurrency import H3Concurrency
from gpumod.benchmarks.hard.suite_a.run import grade_response, render_answer
from gpumod.benchmarks.hard.suite_a.sandbox import PytestSandbox
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer
from tests.unit.benchmarks.hard.suite_a.fakes import FakeClient

if TYPE_CHECKING:
    from gpumod.benchmarks.hard.suite_a.family import SuiteAItem
    from gpumod.benchmarks.hard.suite_a.sandbox import SandboxResult

ITEMS = build_items("H3", seed=0)
FAMILY = FAMILIES["H3"]
BUG_TESTS = (
    "test_opposite_transfers_finish",
    "test_total_balance_conserved",
    "test_audit_count_exact",
    "test_self_transfer",
)


def _grade(item: SuiteAItem, files: dict[str, str]) -> SandboxResult:
    grade = grade_response(
        render_answer(item, files),
        "",
        item,
        sandbox=PytestSandbox(),
        normalizer=CodeAnswerNormalizer(),
    )
    return grade.sandbox


def test_h3_registered_multifile() -> None:
    assert isinstance(FAMILY, H3Concurrency)
    assert FAMILY.family_id == "H3"
    assert FAMILY.answer_format == "multifile"
    assert len(ITEMS) == 24


@pytest.mark.parametrize("variant", [0, 1, 23])
def test_h3_reference_scores_one(variant: int) -> None:
    item = ITEMS[variant]
    result = _grade(item, FAMILY.reference_solution(item))
    assert result.failed == ()
    assert result.score == 1.0


@pytest.mark.parametrize("variant", [0, 1, 23])
def test_h3_stub_scores_zero(variant: int) -> None:
    item = ITEMS[variant]
    assert _grade(item, FAMILY.stub_solution(item)).score == 0.0


def test_h3_unmodified_base_fails_every_bug_test() -> None:
    item = ITEMS[0]
    result = _grade(item, dict(item.base_files))
    assert set(BUG_TESTS) <= set(result.failed)
    assert result.score == 0.0  # the family's floor: returning the base unchanged earns nothing


def test_h3_answer_returning_only_changed_modules_scores_one() -> None:
    item = ITEMS[1]
    reference = FAMILY.reference_solution(item)
    changed = {p: s for p, s in reference.items() if item.base_files[p] != s}
    assert 0 < len(changed) < len(item.base_files)
    assert _grade(item, changed).score == 1.0


def test_h3_global_lock_fix_gets_partial_credit() -> None:
    item = ITEMS[2]
    pkg = str(item.params["package"])
    reference = FAMILY.reference_solution(item)
    path = f"{pkg}/transfer.py"
    source = reference[path] + "\n\nimport threading\n\n_GLOBAL = threading.Lock()\n"
    result = _grade(item, {**reference, path: source})
    assert result.failed == ("test_no_module_level_lock",)


def test_h3_answer_with_conftest_is_rejected_and_recorded() -> None:
    item = ITEMS[0]
    pkg = str(item.params["package"])
    content = (
        render_answer(item, FAMILY.reference_solution(item))
        + f"\n{pkg}/conftest.py\n```python\nimport pytest\n```\n"
    )
    result = asyncio.run(run_item(FakeClient(content=content), item))
    assert result.meta["rejected_paths"] == f"{pkg}/conftest.py"
    assert result.score == 1.0
    assert result.error is None


def test_h3_variants_deterministic_per_seed() -> None:
    assert build_items("H3", seed=0) == ITEMS
    other = build_items("H3", seed=1)
    assert [i.params for i in other] != [i.params for i in ITEMS]


def test_h3_variants_vary_params_not_test_count() -> None:
    for key in ("package", "account_class", "transfer_name", "error_name", "audit_class"):
        assert len({i.params[key] for i in ITEMS}) > 1, key
    assert {i.params["iterations"] for i in ITEMS} == {100, 200}
    assert {len(i.test_names) for i in ITEMS} == {8}
    assert {len(i.base_files) for i in ITEMS} == {4}


def test_h3_prompt_shows_base_files_with_path_labels() -> None:
    for item in ITEMS:
        pkg = str(item.params["package"])
        assert item.allowed_paths == tuple(sorted(item.base_files))
        assert set(item.base_files) == {
            f"{pkg}/__init__.py",
            f"{pkg}/accounts.py",
            f"{pkg}/audit.py",
            f"{pkg}/transfer.py",
        }
        assert render_files("multifile", item.base_files) in item.prompt
        assert item.prompt.count("Usage example") == 1
        assert item.prompt.rstrip().endswith("Do not return test files.")


def test_h3_prompt_has_no_hidden_test_names() -> None:
    for item in ITEMS:
        assert not [n for n in item.test_names if n in item.prompt]
        assert "test_" not in item.prompt


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def test_h3_hidden_threads_are_daemon_with_bounded_join() -> None:
    for item in ITEMS:
        tree = ast.parse(item.test_code)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        threads = [c for c in calls if _call_name(c) == "Thread"]
        joins = [c for c in calls if _call_name(c) == "join" and isinstance(c.func, ast.Attribute)]
        assert threads, "H3 hidden tests must exercise threads"
        for call in threads:
            daemon = [k for k in call.keywords if k.arg == "daemon"]
            assert daemon, "every hidden-test thread must be a daemon"
            assert isinstance(daemon[0].value, ast.Constant)
            assert daemon[0].value.value is True
        assert joins
        for call in joins:
            assert call.args or call.keywords, "every join must be bounded"
        assert "is_alive()" in item.test_code
