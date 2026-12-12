"""Family H5: multi-file refactor, multifile-v1 answer (gpumod-zuxw.4)."""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks.hard.multifile import extract_files
from gpumod.benchmarks.hard.suite_a import FAMILIES, build_items
from gpumod.benchmarks.hard.suite_a.family import render_files
from gpumod.benchmarks.hard.suite_a.h5_refactor import REFACTOR_TESTS, H5Refactor
from gpumod.benchmarks.hard.suite_a.run import grade_response, render_answer
from gpumod.benchmarks.hard.suite_a.sandbox import PytestSandbox
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer

if TYPE_CHECKING:
    from pathlib import Path

    from gpumod.benchmarks.hard.suite_a.family import SuiteAItem
    from gpumod.benchmarks.hard.suite_a.run import SuiteAGrade

ITEMS = build_items("H5", seed=0)
FAMILY = FAMILIES["H5"]


def _grade(item: SuiteAItem, text: str) -> SuiteAGrade:
    return grade_response(
        text, "", item, sandbox=PytestSandbox(), normalizer=CodeAnswerNormalizer()
    )


def _score(item: SuiteAItem, files: dict[str, str]) -> float:
    return _grade(item, render_answer(item, files)).score


def test_h5_registered_multifile() -> None:
    assert isinstance(FAMILY, H5Refactor)
    assert FAMILY.family_id == "H5"
    assert FAMILY.answer_format == "multifile"
    assert len(ITEMS) == 24


@pytest.mark.parametrize("variant", [0, 1, 23])
def test_h5_reference_scores_one(variant: int) -> None:
    item = ITEMS[variant]
    assert _score(item, FAMILY.reference_solution(item)) == 1.0


@pytest.mark.parametrize("variant", [0, 1, 23])
def test_h5_stub_scores_zero(variant: int) -> None:
    item = ITEMS[variant]
    assert _score(item, FAMILY.stub_solution(item)) == 0.0


@pytest.mark.parametrize("variant", [0, 7])
def test_h5_unmodified_base_fails_every_refactor_test(variant: int) -> None:
    item = ITEMS[variant]
    result = PytestSandbox().run(item.base_files, item.test_code, item.test_names)
    assert result.error is None
    assert set(REFACTOR_TESTS) <= set(item.test_names)
    assert set(REFACTOR_TESTS) <= set(result.failed)
    assert result.score == 0.0  # family floor: the unmodified base scores 0


def test_h5_new_file_ports_py_is_allowed_and_extracted() -> None:
    item = ITEMS[0]
    ports = f"{item.params['package']}/ports.py"
    assert ports in item.allowed_paths
    assert ports not in item.base_files
    assert set(item.base_files) < set(item.allowed_paths)
    reference = FAMILY.reference_solution(item)
    extraction = extract_files(render_answer(item, reference), frozenset(item.allowed_paths))
    assert ports in extraction.files
    assert extraction.rejected == ()
    assert "Protocol" in extraction.files[ports]


def test_h5_answer_writing_tests_file_is_rejected_and_recorded() -> None:
    item = ITEMS[0]
    pkg = str(item.params["package"])
    reference = FAMILY.reference_solution(item)
    hostile = {
        "conftest.py": (
            "import pytest\n\ndef pytest_collection_modifyitems(items):\n    items.clear()\n"
        ),
        f"{pkg}/test_shadow.py": "def test_x():\n    assert True\n",
    }
    text = render_answer(item, reference) + "\n" + render_files("multifile", hostile)
    grade = _grade(item, text)
    rejected = str(grade.extraction["rejected_paths"]).split(",")
    assert "conftest.py" in rejected
    assert f"{pkg}/test_shadow.py" in rejected
    assert grade.score == 1.0  # the rejected files never reach the sandbox


def test_h5_variants_deterministic_per_seed() -> None:
    assert build_items("H5", seed=0) == ITEMS
    other = build_items("H5", seed=1)
    assert other != ITEMS
    assert [i.params for i in other] != [i.params for i in ITEMS]


def test_h5_variants_vary_params_not_test_count_or_knob() -> None:
    for key in ("package", "record", "file_store", "service", "store", "old_name", "new_name"):
        assert len({i.params[key] for i in ITEMS}) > 1, key
    assert {len(i.test_names) for i in ITEMS} == {10}
    assert {i.params["files_touched"] for i in ITEMS} == {4}
    for item in ITEMS:
        assert item.params["old_name"] != item.params["new_name"]
        assert len(item.base_files) == 5
        assert len(item.allowed_paths) == 6


def test_h5_prompt_shows_base_files_and_visible_tests_only() -> None:
    for item in ITEMS:
        prompt = item.prompt
        assert render_files("multifile", item.base_files) in prompt
        assert "Existing tests" in prompt
        assert prompt.count("Usage example") == 1
        assert item.test_code not in prompt
        ports = FAMILY.reference_solution(item)[f"{item.params['package']}/ports.py"]
        assert ports.strip() not in prompt
        assert prompt.rstrip().endswith("Do not return test files.")


def test_h5_prompt_has_no_hidden_test_names() -> None:
    for item in ITEMS:
        assert not [n for n in item.test_names if n in item.prompt]


def test_h5_report_expected_matches_base_implementation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = ITEMS[0]
    p = item.params
    pkg = str(p["package"])
    for path, source in item.base_files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        module = importlib.import_module(pkg)
        svc = getattr(module, str(p["service"]))()
        for key, qty in zip(
            str(p["sample_keys"]).split(","), str(p["sample_qtys"]).split(","), strict=True
        ):
            getattr(svc, str(p["add_method"]))(key, int(qty))
        report = getattr(module, str(p["report_fn"]))(svc)
    finally:
        for name in [n for n in sys.modules if n == pkg or n.startswith(pkg + ".")]:
            del sys.modules[name]
    assert report == p["report_expected"]
