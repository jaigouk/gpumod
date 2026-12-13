"""Suite A grader corpus manifest for H artifacts (gpumod-zuxw.5).

Synthetic artifacts are rendered from the real families' reference/stub
solutions with ``render_answer`` and staged into a tmp git repo, so selection
runs against ``git ls-files`` exactly as it does in the real checkout.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks.coding.grader_corpus import CorpusError, git_env
from gpumod.benchmarks.hard.suite_a import FAMILIES, build_items, item_sha256
from gpumod.benchmarks.hard.suite_a.corpus import (
    MANIFEST_DEFAULT,
    ArtifactRef,
    SuiteACorpusRow,
    build_manifest,
    check_manifest,
    load_manifest,
    parse_artifact,
    save_manifest,
    tracked_h_artifacts,
)
from gpumod.benchmarks.hard.suite_a.run import SUITE_A_GRADER_VERSION, render_answer
from tests.unit.benchmarks.hard.suite_a.fakes import FakeSandbox

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from gpumod.benchmarks.hard.suite_a.family import SuiteAItem

BENCH = "docs/benchmarks/20990101_synthetic"
ARM = "arm-x"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _git(root: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 -- fixed git argv in a temp repo
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        env=git_env(),
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    return tmp_path


def _item(family: str, variant: int = 0, seed: int = 0) -> SuiteAItem:
    return build_items(family, seed=seed, count=variant + 1)[variant]


def _artifact_path(family: str, variant: int = 0, arm: str = ARM, bench: str = BENCH) -> str:
    return f"{bench}/hard/artifacts/{arm}/v{variant:03d}/{family}_response.txt"


def _put(root: Path, rel: str, text: str, *, track: bool = True) -> str:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    if track:
        _git(root, "add", rel)
    return rel


def _answer(family: str, kind: str = "reference", variant: int = 0, seed: int = 0) -> str:
    item = _item(family, variant, seed)
    fam = FAMILIES[family]
    files = fam.reference_solution(item) if kind == "reference" else fam.stub_solution(item)
    return render_answer(item, files)


def _items_file(root: Path, specs: list[Mapping[str, object]], bench: str = BENCH) -> None:
    data = {"suite": "A", "item_set_sha256": "sha256:unused", "items": specs}
    _put(root, f"{bench}/items_A.json", json.dumps(data))


def _spec(family: str, variant: int = 0, seed: int = 0) -> dict[str, object]:
    item = _item(family, variant, seed)
    return {"family": family, "variant": variant, "seed": seed, "item_sha256": item_sha256(item)}


def _quiet(_: str) -> None:
    return None


# --------------------------------------------------------------------------- paths


def test_manifest_default_is_a_new_fixture() -> None:
    assert str(MANIFEST_DEFAULT) == "tests/fixtures/grader_corpus_suite_a.jsonl"


def test_parse_artifact_valid() -> None:
    ref = parse_artifact(_artifact_path("H3", 2))
    assert ref == ArtifactRef(bench=BENCH.removeprefix("docs/benchmarks/"), arm=ARM,
                              family_id="H3", variant=2)  # fmt: skip


def test_parse_artifact_nested_bench() -> None:
    ref = parse_artifact("docs/benchmarks/a/b/hard/artifacts/arm/v010/H5_response.txt")
    assert ref is not None
    assert (ref.bench, ref.arm, ref.family_id, ref.variant) == ("a/b", "arm", "H5", 10)


@pytest.mark.parametrize(
    "path",
    [
        "docs/benchmarks/b/artifacts/m/iter_01/L1_response.txt",  # coding corpus layout
        "docs/benchmarks/b/hard/artifacts/arm/v001/H6_response.txt",
        "docs/benchmarks/b/hard/artifacts/arm/v1/H1_response.txt",
        "docs/benchmarks/b/hard/artifacts/arm/vabc/H1_response.txt",
        "docs/benchmarks/hard/artifacts/arm/v000/H1_response.txt",  # no bench
        "docs/benchmarks/b/hard/other/arm/v000/H1_response.txt",
        "docs/benchmarks/b/hard/artifacts/arm/v000/H1_reply.txt",
        "elsewhere/b/hard/artifacts/arm/v000/H1_response.txt",
    ],
)
def test_parse_artifact_rejects(path: str) -> None:
    assert parse_artifact(path) is None


def test_tracked_h_artifacts_only_tracked_h(repo: Path) -> None:
    a = _put(repo, _artifact_path("H1"), _answer("H1"))
    _put(repo, _artifact_path("H2"), _answer("H2"), track=False)
    _put(repo, f"{BENCH}/artifacts/m/iter_01/L1_response.txt", "x")
    assert tracked_h_artifacts(repo) == [a]


# --------------------------------------------------------------------------- build


def test_build_single_file_row(repo: Path) -> None:
    art = _put(repo, _artifact_path("H1"), _answer("H1"))
    sandbox = FakeSandbox()
    rows = build_manifest(repo, sandbox=sandbox, note=_quiet)
    assert len(rows) == 1
    row = rows[0]
    item = _item("H1")
    ref = FAMILIES["H1"].reference_solution(item)
    assert row.artifact == art
    assert (row.arm, row.family_id, row.variant, row.seed) == (ARM, "H1", 0, 0)
    assert row.item_sha256 == item_sha256(item)
    assert row.answer_format == "single"
    assert row.grader_version == SUITE_A_GRADER_VERSION
    assert row.extract_version == "fence-v2"
    assert row.files == {"solution.py": _sha(ref["solution.py"].rstrip())}
    assert row.rejected_paths == []
    assert row.answer_found is True
    total = len(item.test_names)
    assert (row.expected_passed, row.expected_total) == (total, total)
    assert len(sandbox.calls) == 1


def test_build_multifile_row_pins_workspace_and_rejected(repo: Path) -> None:
    item = _item("H3")
    answer = _answer("H3") + "\nevil.py\n```python\nimport os\n```\n"
    _put(repo, _artifact_path("H3"), answer)
    rows = build_manifest(repo, sandbox=FakeSandbox(n_pass=3), note=_quiet)
    row = rows[0]
    assert row.answer_format == "multifile"
    assert row.extract_version == "multifile-v1"
    assert row.extract_rule == "path_labelled"
    assert row.rejected_paths == ["evil.py"]
    assert set(row.files) == set(item.allowed_paths)
    assert (row.expected_passed, row.expected_total) == (3, len(item.test_names))


def test_build_pins_unfenced_prose_rule(repo: Path) -> None:
    _put(repo, _artifact_path("H1"), "no code here at all")
    row = build_manifest(repo, sandbox=FakeSandbox(n_pass=0), note=_quiet)[0]
    assert (row.extract_rule, row.fence_count, row.answer_found) == ("unfenced", 0, True)
    assert row.expected_passed == 0


def test_build_empty_answer_not_found(repo: Path) -> None:
    _put(repo, _artifact_path("H3"), "")
    row = build_manifest(repo, sandbox=FakeSandbox(n_pass=0), note=_quiet)[0]
    assert row.answer_found is False
    assert row.fence_count == 0


def test_build_unwraps_reasoning(repo: Path) -> None:
    wrapped = (
        "<reasoning_content>\nthink ```python\nx = 1\n```\n</reasoning_content>\n\n"
        f"<content>\n{_answer('H1')}\n</content>"
    )
    _put(repo, _artifact_path("H1"), wrapped)
    plain = _put(repo, _artifact_path("H1", arm="arm-y"), _answer("H1"))
    rows = {r.artifact: r for r in build_manifest(repo, sandbox=FakeSandbox(), note=_quiet)}
    assert rows[_artifact_path("H1")].files == rows[plain].files


def test_build_seed_from_items_file(repo: Path) -> None:
    _items_file(repo, [_spec("H1", 0, seed=3)])
    _put(repo, _artifact_path("H1"), _answer("H1", seed=3))
    row = build_manifest(repo, sandbox=FakeSandbox(), note=_quiet)[0]
    assert row.seed == 3
    assert row.item_sha256 == item_sha256(_item("H1", seed=3))


def test_build_seed_fallback_without_items_file(repo: Path) -> None:
    _put(repo, _artifact_path("H1"), _answer("H1", seed=5))
    row = build_manifest(repo, sandbox=FakeSandbox(), default_seed=5, note=_quiet)[0]
    assert row.seed == 5


def test_build_raises_on_item_drift(repo: Path) -> None:
    spec = _spec("H1")
    spec["item_sha256"] = "sha256:" + "0" * 64
    _items_file(repo, [spec])
    _put(repo, _artifact_path("H1"), _answer("H1"))
    with pytest.raises(CorpusError, match="drift"):
        build_manifest(repo, sandbox=FakeSandbox(), note=_quiet)


def test_build_raises_on_missing_items_entry(repo: Path) -> None:
    _items_file(repo, [_spec("H2")])
    _put(repo, _artifact_path("H1"), _answer("H1"))
    with pytest.raises(CorpusError, match="items_A.json"):
        build_manifest(repo, sandbox=FakeSandbox(), note=_quiet)


def test_build_raises_without_artifacts(repo: Path) -> None:
    with pytest.raises(CorpusError, match="no tracked"):
        build_manifest(repo, sandbox=FakeSandbox(), note=_quiet)


# --------------------------------------------------------------------------- manifest io


def test_manifest_round_trip_sorted(repo: Path, tmp_path: Path) -> None:
    _put(repo, _artifact_path("H2"), _answer("H2"))
    _put(repo, _artifact_path("H1"), _answer("H1"))
    rows = build_manifest(repo, sandbox=FakeSandbox(), note=_quiet)
    path = tmp_path / "m" / "c.jsonl"
    save_manifest(path, list(reversed(rows)))
    loaded = load_manifest(path)
    assert loaded == sorted(rows, key=lambda r: r.artifact)
    assert all(isinstance(r, SuiteACorpusRow) for r in loaded)


def test_load_empty_manifest_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("\n")
    with pytest.raises(CorpusError, match="empty"):
        load_manifest(path)


# --------------------------------------------------------------------------- check


def _built(repo: Path, *families: str) -> list[SuiteACorpusRow]:
    for fam in families:
        _put(repo, _artifact_path(fam), _answer(fam))
    return build_manifest(repo, sandbox=FakeSandbox(), note=_quiet)


def test_check_fast_clean_never_runs_sandbox(repo: Path) -> None:
    rows = _built(repo, "H1", "H3")
    sandbox = FakeSandbox()
    assert check_manifest(repo, rows, sandbox=sandbox, note=_quiet) == 0
    assert sandbox.calls == []


def test_check_fast_detects_edited_artifact(repo: Path) -> None:
    rows = _built(repo, "H1", "H3")
    (repo / _artifact_path("H3")).write_text(_answer("H3", "stub"))
    notes: list[str] = []
    assert check_manifest(repo, rows, sandbox=FakeSandbox(), note=notes.append) == 1
    assert any("H3_response.txt" in n and "extraction changed" in n for n in notes)


def test_check_flags_grader_version_mismatch(repo: Path) -> None:
    (row,) = _built(repo, "H1")
    old = row.model_copy(update={"grader_version": "fence-v1+multifile-v0"})
    assert check_manifest(repo, [old], sandbox=FakeSandbox(), note=_quiet) == 1


def test_check_flags_item_drift(repo: Path) -> None:
    (row,) = _built(repo, "H1")
    drifted = row.model_copy(update={"item_sha256": "sha256:" + "1" * 64})
    notes: list[str] = []
    assert check_manifest(repo, [drifted], sandbox=FakeSandbox(), note=notes.append) == 1
    assert any("drift" in n for n in notes)


def test_check_flags_tracked_artifact_without_row(repo: Path) -> None:
    rows = _built(repo, "H1")
    _put(repo, _artifact_path("H2"), _answer("H2"))
    notes: list[str] = []
    assert check_manifest(repo, rows, sandbox=FakeSandbox(), note=notes.append) == 1
    assert any("not in the manifest" in n for n in notes)


def test_check_flags_row_without_artifact(repo: Path) -> None:
    rows = _built(repo, "H1", "H2")
    (repo / _artifact_path("H2")).unlink()
    _git(repo, "rm", "-q", "--cached", _artifact_path("H2"))
    assert check_manifest(repo, rows, sandbox=FakeSandbox(), note=_quiet) == 1


def test_check_validate_pass_drop_is_violation(repo: Path) -> None:
    rows = _built(repo, "H1")
    notes: list[str] = []
    n = check_manifest(repo, rows, validate=True, sandbox=FakeSandbox(n_pass=2), note=notes.append)
    assert n == 1
    assert any("passed" in x for x in notes)


def test_check_validate_pass_gain_is_information(repo: Path) -> None:
    for fam in ("H1",):
        _put(repo, _artifact_path(fam), _answer(fam))
    rows = build_manifest(repo, sandbox=FakeSandbox(n_pass=2), note=_quiet)
    notes: list[str] = []
    assert check_manifest(repo, rows, validate=True, sandbox=FakeSandbox(), note=notes.append) == 0
    assert any("information" in x for x in notes)


def test_check_validate_total_change_is_violation(repo: Path) -> None:
    (row,) = _built(repo, "H1")
    bad = row.model_copy(update={"expected_total": row.expected_total + 1})
    assert check_manifest(repo, [bad], validate=True, sandbox=FakeSandbox(), note=_quiet) == 1


# --------------------------------------------------------------------------- CLI selftest


def _cli(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**git_env(), "PYTHONPATH": os.pathsep.join(sys.path)}
    return subprocess.run(  # noqa: S603 -- this interpreter + the module under test
        [sys.executable, "-m", "gpumod.benchmarks.hard.suite_a.corpus", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_cli_selftest_build_check_validate(repo: Path) -> None:
    _items_file(repo, [_spec("H1"), _spec("H3")])
    for fam in ("H1", "H3"):
        _put(repo, _artifact_path(fam, arm="ref"), _answer(fam, "reference"))
        _put(repo, _artifact_path(fam, arm="stub"), _answer(fam, "stub"))
    built = _cli(repo, "build")
    assert built.returncode == 0, built.stdout + built.stderr
    assert "(4 rows)" in built.stdout
    rows = load_manifest(repo / MANIFEST_DEFAULT)
    for row in rows:
        if row.arm == "ref":
            assert row.expected_passed == row.expected_total > 0, row
        else:
            assert row.expected_passed == 0, row
    fast = _cli(repo, "check")
    assert fast.returncode == 0, fast.stdout + fast.stderr
    assert fast.stdout.splitlines()[-1] == "check: 4 rows, 0 violation(s)"
    slow = _cli(repo, "check", "--validate")
    assert slow.returncode == 0, slow.stdout + slow.stderr
    (repo / _artifact_path("H1", arm="ref")).write_text(_answer("H1", "stub"))
    broken = _cli(repo, "check")
    assert broken.returncode == 1
    assert broken.stdout.splitlines()[-1] == "check: 4 rows, 1 violation(s)"
