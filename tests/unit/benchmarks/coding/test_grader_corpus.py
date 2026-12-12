"""Unit tests for the grader regression corpus harness (gpumod-n40t.3)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from gpumod.benchmarks.coding.grader_corpus import (
    CorpusError,
    UpdateRequest,
    build_manifest,
    check_manifest,
    git_env,
    load_manifest,
    repo_root,
    save_manifest,
    tracked_artifacts,
    update_manifest,
)
from gpumod.benchmarks.coding.levels import ValidationResult

_PASS = ValidationResult(passed=True, pass_rate=1.0, tests_passed=1, tests_total=1)
_FAIL = ValidationResult(passed=False, pass_rate=0.0, tests_passed=0, tests_total=1)


def _git(cwd: Path, *args: str) -> None:
    # git_env() drops GIT_INDEX_FILE etc: under a git pre-commit hook the test's
    # subprocesses would otherwise read/write the real commit's lock index.
    # Signing is off: the fixture must not depend on the user's commit.gpgsign / gpg-agent.
    subprocess.run(  # noqa: S603
        ["git", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        env=git_env(),
    )


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    """A minimal git repo with one bench dir: 1 model, iters 01-02, levels 1-2."""
    root = tmp_path / "repo"
    bench = root / "docs" / "benchmarks" / "20260101_x"
    model = bench / "artifacts" / "m1"
    for it in (1, 2):
        for lv in (1, 2):
            d = model / f"iter_{it:02d}"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"L{lv}_response.txt").write_text(f"```python\nx{it}{lv} = {it}{lv}\n```\n")
    result = {
        "model": {"id": "m1"},
        "iterations": [
            {
                "iteration": it,
                "levels": [{"level": lv, "validation": {"passed": it == 1}} for lv in (1, 2)],
            }
            for it in (1, 2)
        ],
    }
    (bench / "result_m1.json").write_text(json.dumps(result))
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    return root


def _always(result: bool) -> Any:
    def validate(code: str, test_code: str) -> ValidationResult:
        return _PASS if result else _FAIL

    return validate


def test_repo_root_and_tracked_artifacts(fake_repo: Path) -> None:
    assert repo_root(fake_repo) == fake_repo
    names = tracked_artifacts(fake_repo)
    assert len(names) == 4
    assert all(n.endswith("_response.txt") for n in names)


def test_build_selects_multi_fence_failed_and_sampled_passes(fake_repo: Path) -> None:
    # it1 levels passed (stored), it2 levels failed (stored). One response gets a
    # second python fence -> multi-fence selection (a) picks it; (b) picks both
    # it2 rows; (c) samples the first 2 stored-passed rows (it1 L1, L2).
    p = fake_repo / "docs/benchmarks/20260101_x/artifacts/m1/iter_02/L1_response.txt"
    p.write_text("```python\nx = 1\n```\n```python\ny = 2\n```\n")
    _git(fake_repo, "add", "-A")
    _git(fake_repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "fence")
    rows = build_manifest(fake_repo, validate_fn=_always(True))
    paths = [r.artifact for r in rows]
    assert len(rows) == 4  # all four selected: 1 multi-fence + 2 failed + 1 sampled pass
    multi = [r for r in rows if r.expected_rule == "longest_parsing"]
    assert len(multi) == 1
    assert multi[0].artifact.endswith("iter_02/L1_response.txt")
    assert multi[0].expected_fence_index == 0
    # Selection (b) uses the STORED status (it2 failed there); expectations come
    # from re-validation, so those rows still expect a pass (disagreement printed).
    it2 = [
        r
        for r in rows
        if r.artifact.endswith(("iter_02/L1_response.txt", "iter_02/L2_response.txt"))
    ]
    assert len(it2) == 2
    assert paths == sorted(paths)


def test_build_ignores_untracked_files(fake_repo: Path) -> None:
    stray = fake_repo / "docs/benchmarks/20260101_x/artifacts/m1/iter_02/L3_response.txt"
    stray.write_text("```python\nz = 3\n```\n")
    assert not any("L3" in n for n in tracked_artifacts(fake_repo))


def test_check_fast_detects_code_change(fake_repo: Path) -> None:
    rows = build_manifest(fake_repo, validate_fn=_always(True))
    save_manifest(fake_repo / "m.jsonl", rows)
    # Mutate one stored response so its extraction changes.
    target = fake_repo / rows[0].artifact
    target.write_text("```python\nCHANGED = 999\n```\n")
    problems = check_manifest(fake_repo, rows, validate_fn=_always(True), note=lambda _m: None)
    assert problems == 1


def test_check_fast_ack_suppresses(fake_repo: Path) -> None:
    rows = build_manifest(fake_repo, validate_fn=_always(True))
    target = fake_repo / rows[0].artifact
    target.write_text("```python\nCHANGED = 999\n```\n")
    acked = rows[0].model_copy(update={"ack": "gpumod-xxx: intended"})
    problems = check_manifest(
        fake_repo, [acked, *rows[1:]], validate_fn=_always(True), note=lambda _m: None
    )
    assert problems == 0


def test_check_validate_pass_to_fail_exits_1(fake_repo: Path) -> None:
    rows = build_manifest(fake_repo, validate_fn=_always(True))
    # The grader now fails everything that used to pass.
    problems = check_manifest(fake_repo, rows, validate=_always(False), note=lambda _m: None)
    assert problems == len(rows)
    # An acked row is suppressed (information only).
    acked = rows[0].model_copy(update={"ack": "gpumod-xxx: intended"})
    problems = check_manifest(
        fake_repo, [acked, *rows[1:]], validate=_always(False), note=lambda _m: None
    )
    assert problems == len(rows) - 1


def test_update_requires_ticket_and_reason(fake_repo: Path) -> None:
    rows = build_manifest(fake_repo, validate_fn=_always(True))
    with pytest.raises(CorpusError, match="requires --ticket and --reason"):
        update_manifest(fake_repo, rows, UpdateRequest(ticket="", reason=""))


def test_update_never_auto_acks_pass_to_fail(fake_repo: Path) -> None:
    rows = build_manifest(fake_repo, validate_fn=_always(True))
    notes: list[str] = []
    with pytest.raises(CorpusError, match="pass->fail"):
        update_manifest(
            fake_repo,
            rows,
            UpdateRequest(ticket="gpumod-xxx", reason="rule v2"),
            validate_fn=_always(False),
            note=notes.append,
        )
    assert any("UNACKED pass->fail" in n for n in notes)


def test_update_records_previous_grade(fake_repo: Path) -> None:
    # gpumod-n40t.4: GRADER_VERSION is now fence-v2, so pin the OLD baseline
    # explicitly (fence-v1 stays registered forever) and update to the real
    # fence-v2 rule — no stand-in monkeypatch, no corpus grade pinned.
    rows = build_manifest(fake_repo, grader_version="fence-v1", validate_fn=_always(True))
    # Change one artifact's stored response so its extraction changes under the
    # new version; every row is re-stamped to fence-v2 and gets previous+ack.
    target = rows[-1].artifact
    (fake_repo / target).write_text("```python\nCHANGED = 999\n```\n")
    new_rows = update_manifest(
        fake_repo,
        rows,
        UpdateRequest(ticket="gpumod-xxx", reason="rule v2"),
        grader_version="fence-v2",
        validate_fn=_always(True),
        note=lambda _m: None,
    )
    assert all(r.grader_version == "fence-v2" for r in new_rows)
    changed = [r for r in new_rows if r.artifact == target]
    assert changed[0].previous is not None
    assert changed[0].previous.passed is True
    assert changed[0].previous.grader_version == "fence-v1"
    assert changed[0].previous.code_sha256 != changed[0].expected_code_sha256
    assert changed[0].ack == "gpumod-xxx: rule v2"
    assert all(r.previous is not None for r in new_rows)


def test_committed_manifest_fast_check_passes() -> None:
    manifest = Path("tests/fixtures/grader_corpus.jsonl")
    if not manifest.is_file():
        pytest.skip("manifest not built yet")
    rows = load_manifest(manifest)
    assert len(rows) >= 289
    root = repo_root(Path(__file__).parent)
    problems = check_manifest(root, rows, note=lambda _m: None)
    assert problems == 0
