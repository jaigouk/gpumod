"""Tests for the hard-suite per-item record and ``hard/`` results I/O (gpumod-z8t1, E1)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from gpumod.benchmarks.hard.protocol import (
    HardSuiteProtocol,
    hard_protocol_hash,
    load_hard_protocol,
)
from gpumod.benchmarks.hard.results import (
    HARD_SUBDIR,
    SUITE_KEY_FIELDS,
    HardItemResult,
    HardResultFile,
    HardStamp,
    MixedHardProtocolError,
    hard_stamp,
    load_hard_results,
    result_filename,
    write_hard_results,
)
from gpumod.benchmarks.protocol import MixedProtocolError, result_stamp
from gpumod.benchmarks.stats import paired_diff

if TYPE_CHECKING:
    from gpumod.benchmarks.hard.protocol import SuiteId

REPO = Path(__file__).resolve().parents[4]
HARD_FIXTURE = REPO / "tests/fixtures/hard_protocol/hard_protocol.yaml"
HARD_FIXTURE_DIR = REPO / "tests/fixtures/hard_protocol/hard"
E2E_HASH = "sha256:fc6a33f7d1f019b30e05cfdc53b8a1f8970012572c566a117b5dea8392757757"

ARM_A = "qwen36-27b"
ARM_B = "qwen4-35b-a3b-strata-bal"


def _make_hard(**overrides: Any) -> HardSuiteProtocol:
    """A valid two-arm hard protocol (suites A and C) with flat overrides."""
    raw: dict[str, Any] = {
        "schema_version": 1,
        "name": "hard-test",
        "suite_version": 1,
        "parent_protocol_hash": E2E_HASH,
        "arms": [ARM_A, ARM_B],
        "suites": [
            {
                "id": "A",
                "item_set_sha256": "sha256:" + "a" * 64,
                "seeds": [1, 2],
                "max_tokens": 32768,
                "timeout_s": 1800.0,
                "grader_version": "multifile-v1",
            },
            {
                "id": "C",
                "item_set_sha256": "sha256:" + "c" * 64,
                "seeds": [1042],
                "max_tokens": 8192,
                "timeout_s": 3600.0,
                "ctx_tiers": [65536],
                "grader_version": "exact-int-v1",
            },
        ],
    }
    raw.update(overrides)
    return HardSuiteProtocol.model_validate(raw)


def _item(variant: str = "v01", passed: int = 3, total: int = 4, **kw: Any) -> HardItemResult:
    fields: dict[str, Any] = {
        "suite": "A",
        "key": ("H1", variant),
        "score": passed / total,
        "passed": passed,
        "total": total,
    }
    fields.update(kw)
    return HardItemResult(**fields)


@pytest.fixture
def in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """cwd = tmp_path with a hard protocol file at tmp_path/hard_protocol.yaml."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hard_protocol.yaml").write_text("placeholder\n")
    return tmp_path


def _stamp(
    p: HardSuiteProtocol | None = None, arm: str = ARM_A, suite: SuiteId = "A"
) -> HardStamp:
    return hard_stamp(p or _make_hard(), Path("hard_protocol.yaml"), arm, suite)


# --- HardItemResult -------------------------------------------------------------


def test_item_score_must_equal_passed_over_total() -> None:
    assert _item(passed=1, total=3).score == pytest.approx(1 / 3)
    with pytest.raises(ValidationError, match="passed / total"):
        HardItemResult(suite="A", key=("H1", "v01"), score=0.5, passed=1, total=3)


@pytest.mark.parametrize("score", [-0.1, 1.1, math.nan, math.inf])
def test_item_score_bounds(score: float) -> None:
    with pytest.raises(ValidationError):
        HardItemResult(suite="A", key=("H1", "v01"), score=score, passed=0, total=1)


def test_item_passed_cannot_exceed_total() -> None:
    with pytest.raises(ValidationError):
        HardItemResult(suite="A", key=("H1", "v01"), score=1.0, passed=4, total=3)
    with pytest.raises(ValidationError):
        HardItemResult(suite="A", key=("H1", "v01"), score=0.0, passed=0, total=0)


@pytest.mark.parametrize(
    ("suite", "key", "ok"),
    [
        ("A", ("H3", "v07"), True),
        ("B", ("task-01",), True),
        ("C", ("1042", "128k"), True),
        ("A", ("H3",), False),
        ("B", ("task-01", "x"), False),
        ("C", ("1042", "128k", "x"), False),
        ("A", ("H3", ""), False),
    ],
)
def test_item_key_arity_matches_suite(suite: SuiteId, key: tuple[str, ...], ok: bool) -> None:
    assert len(SUITE_KEY_FIELDS[suite]) >= 1

    def build() -> HardItemResult:
        return HardItemResult(suite=suite, key=key, score=1.0, passed=1, total=1)

    if ok:
        assert build().key == key
    else:
        with pytest.raises(ValidationError):
            build()


def test_item_model_failure_record() -> None:
    r = _item(passed=0, total=4, error="timeout", meta={"tokens": 12, "tier": None})
    assert r.error == "timeout"
    assert r.score == 0.0


# --- HardResultFile -------------------------------------------------------------


def test_result_file_rejects_duplicate_keys(in_tmp: Path) -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        HardResultFile(hard_protocol=_stamp(), items=(_item("v01"), _item("v01", passed=1)))


def test_result_file_rejects_item_suite_mismatch(in_tmp: Path) -> None:
    c_item = HardItemResult(suite="C", key=("1042", "64k"), score=1.0, passed=3, total=3)
    with pytest.raises(ValidationError, match="suite"):
        HardResultFile(hard_protocol=_stamp(suite="A"), items=(c_item,))


# --- stamping -------------------------------------------------------------------


def test_hard_stamp_carries_both_hashes_and_cwd_relative_path(in_tmp: Path) -> None:
    p = _make_hard()
    s = hard_stamp(p, in_tmp / "hard_protocol.yaml", ARM_B, "C")
    assert s.hash == hard_protocol_hash(p)
    assert s.parent_protocol_hash == E2E_HASH
    assert s.path == "hard_protocol.yaml"
    assert (s.arm, s.suite) == (ARM_B, "C")


def test_hard_stamp_rejects_unknown_arm_or_suite(in_tmp: Path, tmp_path_factory: Any) -> None:
    p = _make_hard()
    with pytest.raises(ValueError, match="arm"):
        hard_stamp(p, Path("hard_protocol.yaml"), "qwen-nope", "A")
    with pytest.raises(ValueError, match="suite"):
        hard_stamp(p, Path("hard_protocol.yaml"), ARM_A, "B")
    outside = tmp_path_factory.mktemp("elsewhere") / "x.yaml"
    with pytest.raises(ValueError, match="outside the cwd"):
        hard_stamp(p, outside, ARM_A, "A")


# --- write / load ---------------------------------------------------------------


def test_write_then_load_roundtrip(in_tmp: Path) -> None:
    p = _make_hard()
    hard_dir = in_tmp / "bench" / HARD_SUBDIR
    items = (_item("v01", 3, 4), _item("v02", 0, 4, error="timeout"))
    out = write_hard_results(hard_dir, _stamp(p), items)
    assert out == hard_dir / result_filename("A", ARM_A)
    assert out.name == f"hard_A_{ARM_A}.json"
    assert out.read_text().endswith("\n")
    write_hard_results(hard_dir, _stamp(p, arm=ARM_B), (_item("v01", 4, 4),))

    res = load_hard_results(hard_dir)
    assert res.hard_protocol_hash == hard_protocol_hash(p)
    assert res.parent_protocol_hash == E2E_HASH
    assert res.suites() == ("A",)
    assert res.arms("A") == (ARM_A, ARM_B)
    assert res.files[("A", ARM_A)].items == items
    assert res.scores("A", ARM_A) == {("H1", "v01"): 0.75, ("H1", "v02"): 0.0}
    with pytest.raises(ValueError, match="no hard results"):
        res.scores("C", ARM_A)


def test_write_refuses_overwrite_without_flag(in_tmp: Path) -> None:
    hard_dir = in_tmp / HARD_SUBDIR
    write_hard_results(hard_dir, _stamp(), (_item("v01"),))
    with pytest.raises(FileExistsError):
        write_hard_results(hard_dir, _stamp(), (_item("v02"),))
    write_hard_results(hard_dir, _stamp(), (_item("v02"),), overwrite=True)
    assert load_hard_results(hard_dir).scores("A", ARM_A) == {("H1", "v02"): 0.75}
    assert not list(hard_dir.glob("*.tmp"))


def test_write_refuses_mixed_hard_protocol_hash(in_tmp: Path) -> None:
    hard_dir = in_tmp / HARD_SUBDIR
    write_hard_results(hard_dir, _stamp(_make_hard()), (_item(),))
    other = _make_hard(suite_version=2)
    with pytest.raises(MixedHardProtocolError):
        write_hard_results(hard_dir, _stamp(other, arm=ARM_B), (_item(),))
    assert not (hard_dir / result_filename("A", ARM_B)).exists()
    # a mixed parent is refused on write too
    reparented = _make_hard(parent_protocol_hash="sha256:" + "0" * 64)
    with pytest.raises(MixedHardProtocolError):
        write_hard_results(hard_dir, _stamp(reparented, arm=ARM_B), (_item(),))
    assert sorted(f.name for f in hard_dir.iterdir()) == [result_filename("A", ARM_A)]


def _write_raw(hard_dir: Path, name: str, f: HardResultFile) -> None:
    hard_dir.mkdir(parents=True, exist_ok=True)
    (hard_dir / name).write_text(json.dumps(f.model_dump(mode="json")))


def test_load_refuses_mixed_hard_protocol_hash(in_tmp: Path) -> None:
    hard_dir = in_tmp / HARD_SUBDIR
    write_hard_results(hard_dir, _stamp(), (_item(),))
    other = _stamp(_make_hard(suite_version=2), arm=ARM_B)
    _write_raw(
        hard_dir,
        result_filename("A", ARM_B),
        HardResultFile(hard_protocol=other, items=(_item(),)),
    )
    with pytest.raises(MixedHardProtocolError) as exc:
        load_hard_results(hard_dir)
    assert isinstance(exc.value, MixedProtocolError)
    assert isinstance(exc.value, ValueError)
    assert result_filename("A", ARM_B) in str(exc.value)


def test_load_refuses_mixed_parent_protocol_hash(in_tmp: Path) -> None:
    hard_dir = in_tmp / HARD_SUBDIR
    write_hard_results(hard_dir, _stamp(), (_item(),))
    good = _stamp(arm=ARM_B)
    forged = good.model_copy(update={"parent_protocol_hash": "sha256:" + "0" * 64})
    _write_raw(
        hard_dir,
        result_filename("A", ARM_B),
        HardResultFile(hard_protocol=forged, items=(_item(),)),
    )
    with pytest.raises(MixedHardProtocolError, match="parent"):
        load_hard_results(hard_dir)


def test_load_refuses_filename_stamp_mismatch(in_tmp: Path) -> None:
    hard_dir = in_tmp / HARD_SUBDIR
    f = HardResultFile(hard_protocol=_stamp(arm=ARM_A), items=(_item(),))
    _write_raw(hard_dir, result_filename("A", ARM_B), f)
    with pytest.raises(ValueError, match="filename"):
        load_hard_results(hard_dir)


@pytest.mark.parametrize("which", ["hard", "parent"])
def test_load_checks_expected_hashes(in_tmp: Path, which: str) -> None:
    hard_dir = in_tmp / HARD_SUBDIR
    p = _make_hard()
    write_hard_results(hard_dir, _stamp(p), (_item(),))
    wrong = "sha256:" + "0" * 64
    if which == "hard":
        assert load_hard_results(hard_dir, expected_hard_hash=hard_protocol_hash(p))
        with pytest.raises(ValueError, match="expected"):
            load_hard_results(hard_dir, expected_hard_hash=wrong)
    else:
        assert load_hard_results(hard_dir, expected_parent_hash=E2E_HASH)
        with pytest.raises(ValueError, match="expected"):
            load_hard_results(hard_dir, expected_parent_hash=wrong)


def test_load_empty_dir_raises(in_tmp: Path) -> None:
    hard_dir = in_tmp / HARD_SUBDIR
    hard_dir.mkdir()
    with pytest.raises(ValueError, match="no hard"):
        load_hard_results(hard_dir)


def test_load_ignores_non_matching_entries(in_tmp: Path) -> None:
    hard_dir = in_tmp / HARD_SUBDIR
    write_hard_results(hard_dir, _stamp(), (_item(),))
    (hard_dir / "artifacts" / "H1").mkdir(parents=True)
    (hard_dir / "artifacts" / "H1" / "H1_response.txt").write_text("x")
    (hard_dir / "artifacts" / "hard_A_qwen36-27b.json").write_text("{not json")
    (hard_dir / f"hard_A_{ARM_B}.json.tmp").write_text("{truncated")
    (hard_dir / "README").write_text("notes")
    (hard_dir / "hard_C_dir.json").mkdir()
    res = load_hard_results(hard_dir)
    assert list(res.files) == [("A", ARM_A)]


def test_scores_feed_paired_diff(in_tmp: Path) -> None:
    hard_dir = in_tmp / HARD_SUBDIR
    inc = (_item("v01", 2, 4), _item("v02", 4, 4), _item("v03", 1, 4))
    cha = (_item("v01", 3, 4), _item("v02", 4, 4), _item("v04", 0, 4))
    write_hard_results(hard_dir, _stamp(arm=ARM_A), inc)
    write_hard_results(hard_dir, _stamp(arm=ARM_B), cha)
    res = load_hard_results(hard_dir)
    d = paired_diff(res.scores("A", ARM_A), res.scores("A", ARM_B))
    assert d.n == 2
    assert d.mean == pytest.approx(0.125)
    assert d.missing_in_a == 1
    assert d.missing_in_b == 1


def test_hard_result_files_are_invisible_to_existing_readers(in_tmp: Path) -> None:
    out = write_hard_results(in_tmp / HARD_SUBDIR, _stamp(), (_item(),))
    assert not out.name.startswith("result_")
    data = json.loads(out.read_text())
    assert "protocol" not in data
    assert result_stamp(data) is None


def test_committed_hard_fixture_dir_loads() -> None:
    p = load_hard_protocol(HARD_FIXTURE)
    res = load_hard_results(
        HARD_FIXTURE_DIR,
        expected_hard_hash=hard_protocol_hash(p),
        expected_parent_hash=E2E_HASH,
    )
    assert res.parent_protocol_hash == E2E_HASH
    assert res.hard_protocol_hash == hard_protocol_hash(p)
    assert res.suites() == ("A",)
    assert res.arms("A") == (ARM_A, ARM_B)
    for f in res.files.values():
        assert f.hard_protocol.path == "tests/fixtures/hard_protocol/hard_protocol.yaml"
        assert 2 <= len(f.items) <= 3
