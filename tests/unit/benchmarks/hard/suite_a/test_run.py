"""Suite A grading and run_item (gpumod-qui4, Design 4)."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks.coding import grading
from gpumod.benchmarks.coding.code_extraction import split_artifact_response
from gpumod.benchmarks.coding.grader_corpus import _ctx_of
from gpumod.benchmarks.hard.results import SUITE_KEY_FIELDS, HardItemResult
from gpumod.benchmarks.hard.suite_a.family import (
    SUITE_A_VERSION,
    SuiteAItem,
    build_family_items,
    item_sha256,
)
from gpumod.benchmarks.hard.suite_a.run import (
    SINGLE_FILE_GRADER_VERSION,
    SUITE_A_GRADER_VERSION,
    grade_response,
    paired_key_for,
    render_answer,
    run_item,
    selftest,
)
from gpumod.benchmarks.hard.suite_a.sandbox import PytestSandbox
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer
from tests.unit.benchmarks.hard.suite_a.fakes import FakeClient, FakeFamily, FakeSandbox

if TYPE_CHECKING:
    from pathlib import Path

FAMILY = FakeFamily()
ITEM = build_family_items(FAMILY, seed=0, count=1)[0]
TIMING = {"prompt_tokens": 10, "generated_tokens": 20, "prompt_ms": 1.5, "generation_ms": 9.0}


def _multifile_item() -> SuiteAItem:
    tests = "".join(f"\n\ndef test_{i}():\n    assert True\n" for i in range(6))
    return SuiteAItem(
        family_id="H3",
        variant=2,
        seed=0,
        suite_version=SUITE_A_VERSION,
        answer_format="multifile",
        prompt="Fix the package.",
        test_code=tests,
        test_names=tuple(f"test_{i}" for i in range(6)),
        base_files={"pkg/__init__.py": "from pkg.a import A\n", "pkg/a.py": "A = 0\n"},
        allowed_paths=("pkg/__init__.py", "pkg/a.py"),
    )


def test_suite_a_key_fields_match_e1() -> None:
    assert SUITE_KEY_FIELDS["A"] == ("family", "variant")
    assert paired_key_for(ITEM) == ("H5", "0")


async def test_run_item_reference_answer_scores_one() -> None:
    client = FakeClient(content=render_answer(ITEM, FAMILY.reference_solution(ITEM)))
    res = await run_item(client, ITEM)
    assert res.score == 1.0
    assert res.passed == res.total == 6
    assert res.error is None


async def test_run_item_stub_answer_scores_zero() -> None:
    client = FakeClient(content=render_answer(ITEM, FAMILY.stub_solution(ITEM)))
    res = await run_item(client, ITEM)
    assert res.score == 0.0
    assert res.passed == 0
    assert res.total == 6


async def test_run_item_partial_score_is_passed_over_declared_total() -> None:
    client = FakeClient(content=render_answer(ITEM, FAMILY.reference_solution(ITEM)))
    res = await run_item(client, ITEM, sandbox=FakeSandbox(n_pass=4))
    assert (res.passed, res.total) == (4, 6)
    assert res.score == pytest.approx(4 / 6)


async def test_run_item_returns_hard_item_result_with_suite_a_and_family_variant_key() -> None:
    res = await run_item(FakeClient(content="```python\nx = 1\n```"), ITEM, sandbox=FakeSandbox())
    assert isinstance(res, HardItemResult)
    assert res.suite == "A"
    assert res.key == (ITEM.family_id, str(ITEM.variant))


async def test_run_item_score_equals_passed_over_total_fields() -> None:
    res = await run_item(
        FakeClient(content="```python\nx = 1\n```"), ITEM, sandbox=FakeSandbox(n_pass=3)
    )
    assert res.total == len(ITEM.test_names)
    assert res.score == res.passed / res.total
    assert res.duration_s is not None
    assert res.duration_s >= 0


async def test_run_item_meta_is_scalars_only_with_grader_version_and_provenance() -> None:
    client = FakeClient(content="```python\nx = 1\n```", timing=TIMING)
    res = await run_item(client, ITEM, sandbox=FakeSandbox(n_pass=4))
    assert all(v is None or isinstance(v, str | int | float | bool) for v in res.meta.values())
    m = res.meta
    assert m["family"] == "H5"
    assert m["variant"] == 0
    assert m["seed"] == 0
    assert m["suite_version"] == SUITE_A_VERSION
    assert m["item_sha256"] == item_sha256(ITEM)
    assert m["answer_format"] == "single"
    assert m["grader_version"] == "fence-v2"
    assert m["extract_rule"] == "first_python"
    assert m["fence_index"] == 0
    assert m["fence_count"] == 1
    assert m["failed_tests"] == ",".join(ITEM.test_names[4:])
    assert m["sandbox_error"] is None
    assert m["per_test_timeout"] is True
    assert (m["prompt_tokens"], m["generated_tokens"]) == (10, 20)
    assert (m["prompt_ms"], m["generation_ms"]) == (1.5, 9.0)


async def test_run_item_passes_prompt_and_sampler() -> None:
    client = FakeClient(content="```python\nx = 1\n```")
    await run_item(client, ITEM, sampler={"temperature": 0.6}, sandbox=FakeSandbox())
    assert client.prompts == [ITEM.prompt]
    assert client.kwargs == [{"temperature": 0.6}]


async def test_run_item_connection_error_propagates() -> None:
    sandbox = FakeSandbox()
    with pytest.raises(ConnectionError):
        await run_item(FakeClient(raises=ConnectionError("down")), ITEM, sandbox=sandbox)
    assert sandbox.calls == []


async def test_run_item_generation_timeout_records_error_with_zero_passed() -> None:
    sandbox = FakeSandbox()
    res = await run_item(FakeClient(raises=TimeoutError("slow")), ITEM, sandbox=sandbox)
    assert res.error == "generation timeout"
    assert res.passed == 0
    assert res.score == 0.0
    assert res.total == len(ITEM.test_names)
    assert sandbox.calls == []


async def test_run_item_no_extractable_answer_records_error() -> None:
    res = await run_item(FakeClient(content=""), ITEM, sandbox=FakeSandbox(n_pass=0))
    assert res.error == "no extractable answer"
    assert res.passed == 0


async def test_run_item_solution_run_timeout_records_error() -> None:
    sandbox = FakeSandbox(n_pass=1, error="run timeout")
    res = await run_item(FakeClient(content="```python\nx = 1\n```"), ITEM, sandbox=sandbox)
    assert res.error == "solution run timeout"
    assert res.passed == 1


async def test_run_item_grades_off_event_loop_thread() -> None:
    sandbox = FakeSandbox()
    await run_item(FakeClient(content="```python\nx = 1\n```"), ITEM, sandbox=sandbox)
    assert sandbox.thread_ids
    assert sandbox.thread_ids[0] != threading.get_ident()


async def test_run_item_writes_H_response_artifact_with_wrapper(tmp_path: Path) -> None:  # noqa: N802
    client = FakeClient(content="```python\nx = 1\n```", reasoning="think hard")
    await run_item(client, ITEM, sandbox=FakeSandbox(), artifact_dir=tmp_path)
    art = tmp_path / "v000" / "H5_response.txt"
    text = art.read_text()
    assert text == (
        "<reasoning_content>\nthink hard\n</reasoning_content>\n\n"
        "<content>\n```python\nx = 1\n```\n</content>"
    )
    assert split_artifact_response(text) == ("think hard", "```python\nx = 1\n```")

    plain = FakeClient(content="raw answer")
    await run_item(plain, ITEM, sandbox=FakeSandbox(), artifact_dir=tmp_path / "b")
    assert (tmp_path / "b" / "v000" / "H5_response.txt").read_text() == "raw answer"


def test_H_artifact_path_under_hard_artifacts_is_invisible_to_grader_corpus_ctx_of() -> None:  # noqa: N802
    assert _ctx_of("docs/benchmarks/b/hard/artifacts/arm/v000/H2_response.txt") is None
    assert _ctx_of("docs/benchmarks/b/artifacts/arm/iter_00/H2_response.txt") is None
    # sanity: the corpus layout itself is still recognised
    assert _ctx_of("docs/benchmarks/b/artifacts/arm/iter_00/L1_response.txt") is not None


def test_single_file_grader_version_pinned_to_fence_v2(monkeypatch: pytest.MonkeyPatch) -> None:
    assert SINGLE_FILE_GRADER_VERSION == "fence-v2"
    assert SUITE_A_GRADER_VERSION == "fence-v2+multifile-v1"
    monkeypatch.setattr(grading, "GRADER_VERSION", "fence-v1")
    text = (
        "```python\ndef shift(x):\n    return 0\n```\nfinal:\n"
        "```python\ndef shift(x):\n    return x\n```"
    )
    grade = grade_response(
        text, "", ITEM, sandbox=FakeSandbox(), normalizer=CodeAnswerNormalizer()
    )
    assert grade.grader_version == "fence-v2"
    assert grade.extraction["extract_rule"] == "final_self_contained"
    assert grade.extraction["fence_index"] == 1


def test_multifile_workspace_overlays_base_files() -> None:
    item = _multifile_item()
    sandbox = FakeSandbox()
    answer = (
        "pkg/a.py\n```python\nA = 1\n```\nconftest.py\n```python\nx = 1\n```\n```python\ny\n```"
    )
    grade = grade_response(answer, "", item, sandbox=sandbox, normalizer=CodeAnswerNormalizer())
    assert sandbox.calls == [{"pkg/__init__.py": "from pkg.a import A\n", "pkg/a.py": "A = 1\n"}]
    assert grade.grader_version == "multifile-v1"
    assert grade.extraction["rejected_paths"] == "conftest.py"
    assert grade.extraction["unlabelled"] == 1
    assert grade.extraction["duplicates"] == 0
    assert grade.extraction["fence_count"] == 3


def test_render_answer_multifile_round_trips_through_extraction() -> None:
    item = _multifile_item()
    sandbox = FakeSandbox()
    files = {"pkg/a.py": "A = 2\n", "pkg/__init__.py": "from pkg.a import A\n"}
    grade_response(
        render_answer(item, files), "", item, sandbox=sandbox, normalizer=CodeAnswerNormalizer()
    )
    assert sandbox.calls == [files]


async def test_run_item_multifile_no_files_is_no_extractable_answer() -> None:
    item = _multifile_item()
    sandbox = FakeSandbox(n_pass=0)
    res = await run_item(FakeClient(content="I would fix it."), item, sandbox=sandbox)
    assert res.error == "no extractable answer"
    assert sandbox.calls == [dict(item.base_files)]
    assert res.meta["grader_version"] == "multifile-v1"


def test_selftest_returns_zero_for_good_family(capsys: pytest.CaptureFixture[str]) -> None:
    fam = FakeFamily()
    assert selftest("H5", count=2, families={"H5": fam}, sandbox=PytestSandbox()) == 0
    assert "H5 selftest: 2/2 reference=1.0, 2/2 stub=0.0" in capsys.readouterr().out


def test_selftest_returns_nonzero_when_reference_fails(capsys: pytest.CaptureFixture[str]) -> None:
    fam = FakeFamily(broken_reference=True)
    assert selftest("H5", count=2, families={"H5": fam}, sandbox=PytestSandbox()) != 0
    out = capsys.readouterr().out
    assert "v001" in out
    assert "H5 selftest: 1/2 reference=1.0, 2/2 stub=0.0" in out
