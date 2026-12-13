"""Suite B families B1-B4: reference = 1.0, no-op = 0.0, determinism, privacy (gpumod-evnw)."""

from __future__ import annotations

import pytest

from gpumod.benchmarks.hard.suite_b import FAMILIES
from gpumod.benchmarks.hard.suite_b.sandbox import BwrapSandbox, scorable_files
from gpumod.benchmarks.hard.suite_b.task import (
    DEFAULT_VARIANTS,
    MAX_FILES,
    MIN_FILES,
    apply_patch,
    build_family_tasks,
    variant_rng,
)

FAMILY_IDS = sorted(FAMILIES)
_CASES = [(fid, v) for fid in FAMILY_IDS for v in (0, 1)]


@pytest.fixture(scope="module")
def sandbox() -> BwrapSandbox:
    return BwrapSandbox()


def test_four_families_registered() -> None:
    assert FAMILY_IDS == ["B1", "B2", "B3", "B4"]


@pytest.mark.parametrize(("family_id", "variant"), _CASES)
def test_family_reference_patch_scores_one_and_noop_scores_zero(
    sandbox: BwrapSandbox, family_id: str, variant: int
) -> None:
    family = FAMILIES[family_id]
    task = build_family_tasks(family, seed=0, count=variant + 1)[variant]
    for patch, expected in ((family.reference_patch(task), 1.0), (family.noop_patch(task), 0.0)):
        files = scorable_files(apply_patch(task.repo_files, patch))
        result = sandbox.run_hidden(files, task.hidden_tests, task.test_names)
        assert result.error is None, result
        assert result.score == expected, (family_id, variant, expected, result.failed)


@pytest.mark.parametrize("family_id", FAMILY_IDS)
def test_family_variants_deterministic_per_seed_and_no_test_names_in_issue(
    family_id: str,
) -> None:
    family = FAMILIES[family_id]
    tasks = build_family_tasks(family, seed=0, count=DEFAULT_VARIANTS)
    again = family.make_task(3, variant_rng(family_id, 3, 0), seed=0)
    assert again == tasks[3]
    other_seed = build_family_tasks(family, seed=1, count=4)
    assert [t.issue for t in other_seed] != [t.issue for t in tasks[:4]]
    for task in tasks:
        assert not [n for n in task.test_names if n in task.issue]
        assert MIN_FILES <= len(family.reference_patch(task)) <= MAX_FILES
        assert family.noop_patch(task) == {}
        blob = task.issue + task.hidden_tests + "".join(task.repo_files.values())
        assert "/home/" not in blob
        assert "~/" not in blob


@pytest.mark.parametrize("family_id", FAMILY_IDS)
def test_family_variants_change_names(family_id: str) -> None:
    tasks = build_family_tasks(FAMILIES[family_id], seed=0, count=DEFAULT_VARIANTS)
    packages = {
        p.split("/")[0]
        for t in tasks
        for p in t.repo_files
        if p.count("/") == 1 and p.endswith("/__init__.py")
    }
    assert len(packages) >= 3


def test_b4_module_named_like_its_function_still_scores_one(sandbox: BwrapSandbox) -> None:
    # Regression: the package rebinds ``pkg.dispatch`` to the function, so the hidden
    # tests must resolve modules with import_module (selftest caught B4 at 0.8).
    family = FAMILIES["B4"]
    tasks = build_family_tasks(family, seed=0, count=DEFAULT_VARIANTS)
    task = next(t for t in tasks if t.params["dispatch_mod"] == "dispatch")
    files = scorable_files(apply_patch(task.repo_files, family.reference_patch(task)))
    assert sandbox.run_hidden(files, task.hidden_tests, task.test_names).score == 1.0
