"""Tests for the descriptive ``gen:hard`` block of the dedicated report (gpumod-qbtj).

The block is rendered only when ``--hard DIR`` is given (DIR is an E1
``hard/`` results directory, gpumod-z8t1). Without it, every render must stay
byte-identical; the pinned sha256 below is the e2e fixture render at HEAD
939a45a.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from gpumod.benchmarks.dedicated_report import (
    HARD_GEN,
    HARD_HEADING,
    HardData,
    ReportInputs,
    check_readme,
    hard_data_from_items,
    main,
    render,
    write_readme,
)
from gpumod.benchmarks.hard.results import HardItemResult, HardStamp, write_hard_results
from gpumod.benchmarks.protocol import load_protocol, protocol_hash
from gpumod.benchmarks.stats import paired_ci, paired_diff
from tests.unit.benchmarks.test_dedicated_report import (
    CH,
    E2E,
    INC,
    _gen_body,
    _inputs,
    _set_prose,
)

# Regenerated after registry port unification (strata-bal 7130->7153, strata-compact 7131->7154).
GOLDEN_E2E_SHA256 = "6d511366782bab10ae020c415efc7549f370ab86386c581a21b1dd39ed1ccad6"
HARD_FIXTURE = "tests/fixtures/hard_protocol/hard"
HARD_PROTOCOL_FIXTURE = "tests/fixtures/hard_protocol/hard_protocol.yaml"
_DASH = "—"
_TOTAL = 20  # passed / 20 -> scores in steps of 0.05

Scores = dict[str, dict[str, dict[tuple[str, ...], float]]]


def _item(suite: str, key: tuple[str, ...], score: float) -> HardItemResult:
    passed = round(score * _TOTAL)
    return HardItemResult.model_validate(
        {"suite": suite, "key": key, "score": passed / _TOTAL, "passed": passed, "total": _TOTAL}
    )


def _hard(
    scores: Scores, *, parent: str = "sha256:parent", hard_hash: str = "sha256:hard"
) -> HardData:
    pairs = [
        (arm, _item(suite, key, score))
        for suite, arms in scores.items()
        for arm, keyed in arms.items()
        for key, score in keyed.items()
    ]
    return hard_data_from_items(pairs, hard_protocol_hash=hard_hash, parent_protocol_hash=parent)


def _inputs_with(hard: HardData | None) -> ReportInputs:
    base = _inputs()
    return ReportInputs(
        protocol=base.protocol,
        decision=base.decision,
        triage=base.triage,
        probes=base.probes,
        launch_checks=base.launch_checks,
        appendices=base.appendices,
        hard=hard,
    )


def _a(*pairs: tuple[str, float]) -> dict[tuple[str, ...], float]:
    """Suite-A keys from ``("H1/v01", 0.5)`` pairs."""
    return {tuple(k.split("/")): v for k, v in pairs}


_PAIRED: Scores = {
    "A": {
        INC: _a(("H1/v01", 0.5), ("H2/v01", 0.7), ("H3/v01", 0.6)),
        CH: _a(("H1/v01", 0.6), ("H2/v01", 0.9), ("H3/v01", 0.65)),
    }
}


def _body(scores: Scores, **kwargs: Any) -> str:
    return render(_inputs_with(_hard(scores, **kwargs)))[HARD_GEN]


def _row(body: str, suite: str, arm: str) -> list[str]:
    prefix = f"| {suite} | {arm} |"
    lines = [line for line in body.splitlines() if line.startswith(prefix)]
    assert len(lines) == 1, f"expected one row for {suite}/{arm}: {lines}"
    return [c.strip() for c in lines[0].strip("|").split("|")]


def _rows(body: str) -> list[list[str]]:
    return [
        [c.strip() for c in line.strip("|").split("|")]
        for line in body.splitlines()
        if line.startswith("| ") and not line.startswith("| Suite")
    ]


def _cli_base() -> list[str]:
    return [
        "--bench-dir",
        E2E,
        "--protocol",
        f"{E2E}/protocol.yaml",
        "--decision",
        f"{E2E}/decision.json",
        "--triage",
        f"{E2E}/triage.json",
        "--launch-checks",
        f"{E2E}/smoke/launch_checks.jsonl",
        "--appendix",
        f"aw_secondary={E2E}/aw_secondary",
    ]


# ---------------------------------------------------------------------------
# Characterization: without --hard nothing changes
# ---------------------------------------------------------------------------


def test_e2e_render_without_hard_matches_pinned_sha256(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    assert main([*_cli_base(), "--write", str(readme)]) == 0
    assert hashlib.sha256(readme.read_bytes()).hexdigest() == GOLDEN_E2E_SHA256
    assert main([*_cli_base(), "--check", str(readme)]) == 0


def test_render_without_hard_has_no_hard_block(tmp_path: Path) -> None:
    rendered = render(_inputs())
    assert "hard" not in rendered
    text = write_readme(tmp_path / "README.md", rendered, existing=None)
    assert HARD_HEADING not in text
    assert "gen:hard" not in text


# ---------------------------------------------------------------------------
# Block content
# ---------------------------------------------------------------------------


def test_hard_block_heading_and_body_say_descriptive_not_deciding(tmp_path: Path) -> None:
    assert HARD_HEADING == "Harder suite (descriptive, not deciding)"
    rendered = render(_inputs_with(_hard(_PAIRED)))
    text = write_readme(tmp_path / "README.md", rendered, existing=None)
    assert f"## {HARD_HEADING}\n\n<!-- gen:hard -->\n" in text
    body = rendered[HARD_GEN]
    assert body.startswith("Descriptive, not deciding:")
    assert "never enter the decision rule" in body
    # no decision language and no NI p-value (R6)
    for word in ("adopt", "reject", "p-value", "margin", "winner", "verdict:"):
        assert word not in body.lower()
    assert body.endswith("\n")


def test_hard_block_per_arm_suite_means_and_item_counts() -> None:
    scores: Scores = {
        "C": {
            INC: {("1042", "64k"): 1.0, ("1043", "64k"): 0.5},
            CH: {("1042", "64k"): 0.5, ("1043", "64k"): 0.5},
        },
        "A": {
            INC: _a(("H1/v01", 0.5), ("H2/v01", 0.7), ("H3/v01", 0.6)),
            CH: _a(("H1/v01", 0.6), ("H2/v01", 0.9)),
        },
    }
    body = _body(scores)
    rows = _rows(body)
    # suites sorted, incumbent first within a suite
    assert [(r[0], r[1]) for r in rows] == [("A", INC), ("A", CH), ("C", INC), ("C", CH)]
    assert _row(body, "A", INC)[2:4] == ["0.600", "3"]
    assert _row(body, "A", CH)[2:4] == ["0.750", "2"]
    assert _row(body, "C", INC)[2:4] == ["0.750", "2"]
    assert _row(body, "C", CH)[2:4] == ["0.500", "2"]
    # incumbent row has no diff / paired n / missing
    assert _row(body, "A", INC)[4:] == [_DASH, _DASH, _DASH]


def test_hard_block_paired_diff_matches_stats_challenger_minus_incumbent() -> None:
    body = _body(_PAIRED)
    d = paired_diff(_PAIRED["A"][INC], _PAIRED["A"][CH])
    lo, hi = paired_ci(d, confidence=0.95)
    assert d.n == 3
    assert d.mean > 0  # challenger scores higher -> positive diff
    row = _row(body, "A", CH)
    assert row[4] == f"{d.mean:.3f} [{lo:.3f}, {hi:.3f}]"
    assert row[5] == "3"
    assert row[6] == "0"
    assert "Missing keys: none." in body


@pytest.mark.parametrize(
    ("inc", "ch", "missing_cell", "line"),
    [
        (
            _a(("H1/v01", 0.5), ("H2/v01", 0.5)),
            _a(("H1/v01", 0.5), ("H2/v01", 0.5), ("H1/v03", 1.0)),
            "1",
            "not in incumbent: H1/v03",
        ),
        (
            _a(("H1/v01", 0.5), ("H2/v01", 0.5), ("H2/v07", 0.0), ("H3/v01", 0.0)),
            _a(("H1/v01", 0.5), ("H2/v01", 0.5)),
            "2",
            "not in challenger: H2/v07, H3/v01",
        ),
        (
            _a(("H1/v01", 0.5), ("H2/v01", 0.5), ("H2/v07", 0.0), ("H3/v01", 0.0)),
            _a(("H1/v01", 0.5), ("H2/v01", 0.5), ("H1/v03", 1.0)),
            "3",
            "not in incumbent: H1/v03; not in challenger: H2/v07, H3/v01",
        ),
    ],
    ids=["missing-in-incumbent", "missing-in-challenger", "both"],
)
def test_hard_block_lists_missing_keys_never_imputed(
    inc: dict[tuple[str, ...], float],
    ch: dict[tuple[str, ...], float],
    missing_cell: str,
    line: str,
) -> None:
    body = _body({"A": {INC: inc, CH: ch}})
    assert "Missing keys (listed, never imputed):" in body
    assert f"- A, `{CH}`: {line}\n" in body
    row = _row(body, "A", CH)
    assert row[6] == missing_cell
    # paired over shared keys only: H1/v01 and H2/v01, diff 0
    assert row[4] == "0.000 [0.000, 0.000]"
    assert row[5] == "2"
    # each mean uses only that arm's own keys (nothing imputed as 0)
    assert _row(body, "A", INC)[2] == f"{sum(inc.values()) / len(inc):.3f}"
    assert row[2] == f"{sum(ch.values()) / len(ch):.3f}"
    assert row[3] == str(len(ch))


@pytest.mark.parametrize(
    ("ch", "diff_cell", "paired_n"),
    [
        (_a(("H5/v01", 0.5)), _DASH, "0"),
        (_a(("H1/v01", 0.75)), f"0.250 {_DASH}", "1"),
    ],
    ids=["n0", "n1"],
)
def test_hard_block_small_paired_n_renders_dash_ci(
    ch: dict[tuple[str, ...], float], diff_cell: str, paired_n: str
) -> None:
    body = _body({"A": {INC: _a(("H1/v01", 0.5)), CH: ch}})
    row = _row(body, "A", CH)
    assert row[4] == diff_cell
    assert row[5] == paired_n
    assert "[0.250, 0.250]" not in body  # never a zero-width CI for one pair


def test_hard_block_suite_absent_for_incumbent() -> None:
    body = _body(
        {
            "A": _PAIRED["A"],
            "C": {CH: {("1042", "64k"): 1.0, ("1043", "64k"): 0.5}},
        }
    )
    rows = [(r[0], r[1]) for r in _rows(body)]
    assert ("C", INC) not in rows
    row = _row(body, "C", CH)
    assert row[2:] == ["0.750", "2", _DASH, "0", "2"]
    assert f"- C, `{CH}`: not in incumbent: 1042/64k, 1043/64k\n" in body


@pytest.mark.parametrize("matches", [True, False], ids=["matches", "differs"])
def test_hard_block_parent_hash_match_label(matches: bool) -> None:
    inputs = _inputs()
    own = protocol_hash(inputs.protocol)
    parent = own if matches else "sha256:" + "0" * 64
    body = render(_inputs_with(_hard(_PAIRED, parent=parent, hard_hash="sha256:hh")))[HARD_GEN]
    assert "- Hard protocol: `sha256:hh`\n" in body
    if matches:
        assert f"- Parent protocol: `{own}` (matches this run's protocol)\n" in body
    else:
        assert (
            f"- Parent protocol: `{parent}` (differs from this run's protocol `{own}`)\n" in body
        )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_hard_data_from_items_rejects_duplicate_key() -> None:
    pairs = [(INC, _item("A", ("H1", "v01"), 0.5)), (INC, _item("A", ("H1", "v01"), 1.0))]
    with pytest.raises(ValueError, match="duplicate"):
        hard_data_from_items(pairs, hard_protocol_hash="sha256:h", parent_protocol_hash="sha256:p")
    # the same key under another arm or suite is fine
    ok = hard_data_from_items(
        [(INC, _item("A", ("H1", "v01"), 0.5)), (CH, _item("A", ("H1", "v01"), 1.0))],
        hard_protocol_hash="sha256:h",
        parent_protocol_hash="sha256:p",
    )
    assert ok.scores["A"][INC][("H1", "v01")] == 0.5
    assert ok.scores["A"][CH][("H1", "v01")] == 1.0


def test_hard_data_keys_inserted_sorted() -> None:
    hd = _hard({"A": {INC: _a(("H3/v01", 0.0), ("H1/v02", 0.5), ("H1/v01", 1.0))}})
    assert list(hd.scores["A"][INC]) == [("H1", "v01"), ("H1", "v02"), ("H3", "v01")]


def _stamp(arm: str, *, suite: str = "A", hard_hash: str | None = None) -> HardStamp:
    fixture = json.loads((Path(HARD_FIXTURE) / f"hard_A_{INC}.json").read_text())
    stamp = dict(fixture["hard_protocol"])
    stamp.update(arm=arm, suite=suite)
    if hard_hash is not None:
        stamp["hash"] = hard_hash
    return HardStamp.model_validate(stamp)


def test_hard_arm_not_in_protocol_rejected(tmp_path: Path) -> None:
    hard_dir = tmp_path / "hard"
    write_hard_results(hard_dir, _stamp("qwen-nope"), [_item("A", ("H1", "v01"), 0.5)])
    with pytest.raises(ValueError, match="hard arm qwen-nope is not one of the protocol arms"):
        ReportInputs.load(
            bench_dir=Path(E2E),
            protocol=Path(E2E) / "protocol.yaml",
            decision=Path(E2E) / "decision.json",
            hard=hard_dir,
        )


def test_load_reads_e1_fixture_dir() -> None:
    inputs = ReportInputs.load(
        bench_dir=Path(E2E),
        protocol=Path(E2E) / "protocol.yaml",
        decision=Path(E2E) / "decision.json",
        hard=Path(HARD_FIXTURE),
    )
    assert inputs.hard is not None
    assert inputs.hard.parent_protocol_hash == protocol_hash(
        load_protocol(Path(E2E) / "protocol.yaml")
    )
    assert inputs.hard.scores["A"][INC] == {
        ("H1", "v01"): 1.0,
        ("H2", "v01"): 0.4,
        ("H3", "v01"): 0.0,
    }
    assert inputs.hard.scores["A"][CH] == {("H1", "v01"): 0.75, ("H2", "v01"): 1.0}


# ---------------------------------------------------------------------------
# README placement + check
# ---------------------------------------------------------------------------


def test_write_places_hard_block_after_verdict_before_appendices(tmp_path: Path) -> None:
    from gpumod.benchmarks.dedicated_report import DirAppendix

    base = _inputs(appendices={"zz": DirAppendix(rows=())})
    inputs = ReportInputs(
        protocol=base.protocol,
        decision=base.decision,
        triage=base.triage,
        appendices=base.appendices,
        hard=_hard(_PAIRED),
    )
    text = write_readme(tmp_path / "README.md", render(inputs), existing=None)
    verdict = text.index("<!-- /prose:verdict-notes -->")
    heading = text.index(f"## {HARD_HEADING}")
    appendix = text.index("## Appendix zz")
    assert verdict < heading < appendix
    assert text.count("<!-- gen:hard -->") == 1


def test_check_ok_with_hard_and_prose_decimal_backed_by_hard_block(tmp_path: Path) -> None:
    rendered = render(_inputs_with(_hard(_PAIRED)))
    readme = tmp_path / "README.md"
    text = write_readme(readme, rendered, existing=None)
    assert check_readme(text, rendered) == []
    mean = _row(rendered[HARD_GEN], "A", CH)[2]
    assert mean == "0.717"
    cited = _set_prose(
        text, "caveats", f"On the harder suite the challenger averaged {mean} on suite A.\n"
    )
    assert check_readme(cited, rendered) == []
    # the same prose in a README without the hard block is unbacked
    plain = render(_inputs())
    plain_text = write_readme(tmp_path / "PLAIN.md", plain, existing=None)
    plain_cited = _set_prose(
        plain_text, "caveats", f"The challenger averaged {mean} on suite A.\n"
    )
    assert "unbacked 0.717 in prose caveats" in check_readme(plain_cited, plain)


def test_hard_render_deterministic_and_has_no_local_paths(tmp_path: Path) -> None:
    inputs = ReportInputs.load(
        bench_dir=Path(E2E),
        protocol=Path(E2E) / "protocol.yaml",
        decision=Path(E2E) / "decision.json",
        hard=Path(HARD_FIXTURE),
    )
    first = render(inputs)[HARD_GEN]
    second = render(inputs)[HARD_GEN]
    assert first == second
    assert "/home/" not in first
    assert str(Path.cwd()) not in first
    assert "hard_protocol.yaml" not in first
    assert HARD_FIXTURE not in first
    assert "tests/" not in first


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_hard_write_then_check_ok(tmp_path: Path) -> None:
    hard_dir = tmp_path / "hard"
    write_hard_results(
        hard_dir, _stamp(INC), [_item("A", ("H1", "v01"), 0.5), _item("A", ("H2", "v01"), 1.0)]
    )
    write_hard_results(
        hard_dir, _stamp(CH), [_item("A", ("H1", "v01"), 0.75), _item("A", ("H2", "v01"), 1.0)]
    )
    readme = tmp_path / "README.md"
    args = [*_cli_base(), "--hard", str(hard_dir)]
    assert main([*args, "--write", str(readme)]) == 0
    text = readme.read_text()
    body = _gen_body(text, "hard")
    assert "(matches this run's protocol)" in body
    assert _row(body, "A", CH)[4:] == ["0.125 [-1.463, 1.713]", "2", "0"]
    assert main([*args, "--check", str(readme)]) == 0
    # a second --write is a fixed point
    assert main([*args, "--write", str(readme)]) == 0
    assert readme.read_text() == text


def test_cli_check_without_hard_on_hard_readme_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    readme = tmp_path / "README.md"
    assert main([*_cli_base(), "--hard", HARD_FIXTURE, "--write", str(readme)]) == 0
    capsys.readouterr()
    assert main([*_cli_base(), "--check", str(readme)]) == 1
    assert "unknown gen block hard" in capsys.readouterr().err
    # --write without --hard over that README refuses (exit 2, untouched)
    before = readme.read_text()
    assert main([*_cli_base(), "--write", str(readme)]) == 2
    assert "unexpected gen block(s)" in capsys.readouterr().err
    assert readme.read_text() == before


def _empty_dir(tmp_path: Path) -> Path:
    d = tmp_path / "hard"
    d.mkdir()
    return d


def _mixed_dir(tmp_path: Path) -> Path:
    d = tmp_path / "hard"
    shutil.copytree(HARD_FIXTURE, d)
    path = d / f"hard_A_{CH}.json"
    data = json.loads(path.read_text())
    data["hard_protocol"]["hash"] = "sha256:" + "1" * 64
    path.write_text(json.dumps(data))
    return d


def _foreign_arm_dir(tmp_path: Path) -> Path:
    d = tmp_path / "hard"
    write_hard_results(d, _stamp("qwen-nope"), [_item("A", ("H1", "v01"), 0.5)])
    return d


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (_empty_dir, "no hard result files"),
        (_mixed_dir, "hard_protocol_hash"),
        (_foreign_arm_dir, "hard arm qwen-nope is not one of the protocol arms"),
    ],
    ids=["empty-dir", "mixed-hash", "arm-not-in-protocol"],
)
def test_cli_hard_bad_dir_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], make: Any, message: str
) -> None:
    hard_dir = make(tmp_path)
    readme = tmp_path / "README.md"
    assert main([*_cli_base(), "--hard", str(hard_dir), "--write", str(readme)]) == 2
    assert message in capsys.readouterr().err
    assert not readme.exists()  # never partially rendered
