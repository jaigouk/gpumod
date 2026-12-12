"""Pilot summary: paired sd, s/item, n via n_paired_ni, the B rule and the knobs (gpumod-t7rl)."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks import stats
from gpumod.benchmarks.hard import pilot
from gpumod.benchmarks.hard.harness import main as harness_main
from gpumod.benchmarks.hard.results import (
    HardItemResult,
    HardResultFile,
    HardResults,
    HardStamp,
    write_hard_results,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from gpumod.benchmarks.hard.protocol import SuiteId

INC = "swift-qwen4-35b-gsq-iq3xxs-xhigh"
CHA = "swift-qwen4-35b-gsq-iq3xxs-xhigh-code"  # challenger: the prod code-mode preset
H = "sha256:" + "a" * 64
P = "sha256:" + "b" * 64

Row = tuple[tuple[str, ...], float, float | None]  # key, score, duration


def _stamp(suite: SuiteId, arm: str) -> HardStamp:
    return HardStamp(hash=H, parent_protocol_hash=P, path="x/hard.yaml", arm=arm, suite=suite)


def _item(suite: SuiteId, key: tuple[str, ...], score: float, dur: float | None) -> HardItemResult:
    total = 6 if suite == "A" else 3
    passed = round(score * total)
    return HardItemResult(
        suite=suite, key=key, score=passed / total, passed=passed, total=total, duration_s=dur
    )


def _file(suite: SuiteId, arm: str, rows: Sequence[Row]) -> HardResultFile:
    return HardResultFile(
        hard_protocol=_stamp(suite, arm),
        items=tuple(_item(suite, k, s, d) for k, s, d in rows),
    )


def _results(files: Mapping[tuple[SuiteId, str], Sequence[Row]]) -> HardResults:
    return HardResults(
        hard_protocol_hash=H,
        parent_protocol_hash=P,
        files={k: _file(k[0], k[1], rows) for k, rows in files.items()},
    )


A_INC: list[Row] = [
    (("H1", "0"), 1.0, 10.0),
    (("H1", "1"), 0.5, 20.0),
    (("H2", "0"), 1.0, None),
    (("H2", "1"), 0.0, 30.0),
]
A_CHA: list[Row] = [
    (("H1", "0"), 5 / 6, 4.0),
    (("H1", "1"), 1.0, 6.0),
    (("H2", "0"), 0.0, 8.0),
    (("H2", "1"), 0.0, None),
]
C_INC: list[Row] = [
    (("1000", "64k"), 1.0, 100.0),
    (("1001", "64k"), 2 / 3, 100.0),
    (("1010", "128k"), 1 / 3, 300.0),
]
C_CHA: list[Row] = [
    (("1000", "64k"), 0.0, 50.0),
    (("1001", "64k"), 1.0, 70.0),
    (("1010", "128k"), 1.0, 90.0),
]


def _full() -> HardResults:
    return _results({("A", INC): A_INC, ("A", CHA): A_CHA, ("C", INC): C_INC, ("C", CHA): C_CHA})


def _scores(rows: Sequence[Row], suite: SuiteId) -> dict[tuple[str, ...], float]:
    return {k: _item(suite, k, s, d).score for k, s, d in rows}


# --------------------------------------------------------------------------- suites


def test_summarize_suite_sd_equals_stats_paired_diff() -> None:
    s = pilot.summarize_suite(_full(), "A", INC, CHA)
    d = stats.paired_diff(_scores(A_INC, "A"), _scores(A_CHA, "A"))
    assert s.n_paired == d.n == 4
    assert s.diff_sd == pytest.approx(d.sd)
    assert s.diff_mean == pytest.approx(d.mean)
    assert s.mean_challenger - s.mean_incumbent == pytest.approx(d.mean)  # type: ignore[operator]


def test_s_per_item_is_mean_duration_ignoring_none() -> None:
    s = pilot.summarize_suite(_full(), "A", INC, CHA)
    assert s.s_per_item[INC] == pytest.approx(20.0)  # (10 + 20 + 30) / 3, None skipped
    assert s.s_per_item[CHA] == pytest.approx(6.0)
    assert s.n_required is not None
    assert s.wall_min_per_arm[CHA] == pytest.approx(s.n_required * 6.0 / 60)


@pytest.mark.parametrize(("sd", "n"), [(0.3, 56), (0.4, 99), (0.5, 155)])
def test_n_required_uses_n_paired_ni_r2_parameters(sd: float, n: int) -> None:
    assert (pilot.NI_MARGIN, pilot.ALPHA_ONE_SIDED, pilot.POWER) == (0.10, 0.05, 0.80)
    assert pilot.n_required(sd) == n
    assert n == stats.n_paired_ni(sd, 0.10, alpha_one_sided=0.05, power=0.80)


def test_n_required_none_without_sd() -> None:
    assert pilot.n_required(None) is None


@pytest.mark.parametrize(
    ("sd", "decision"), [(0.34, "GO"), (0.35, "GO"), (0.351, "NO-GO"), (None, "NO-GO")]
)
def test_decide_b_go_iff_projected_sd_at_most_035(sd: float | None, decision: str) -> None:
    assert pilot.B_SD_THRESHOLD == 0.35
    assert pilot.decide_b(sd) == decision


def test_projected_b_sd_is_max_of_suite_a_and_suite_c() -> None:
    """Operator ruling R-proj 2026-12-12: max(A sd, C sd), not suite A alone."""
    assert pilot.B_SD_SOURCES == ("A", "C")
    s = pilot.summarize_results(_full(), incumbent=INC, challenger=CHA)
    by = {x.suite: x for x in s.suites}
    assert by["A"].diff_sd is not None
    assert by["C"].diff_sd is not None
    assert by["C"].diff_sd > by["A"].diff_sd  # the fixture makes C the noisier suite
    assert s.projected_b_sd == pytest.approx(max(by["A"].diff_sd, by["C"].diff_sd))
    assert s.projected_b_sd != pytest.approx(by["A"].diff_sd)


def test_projected_b_sd_none_when_either_source_suite_lacks_sd() -> None:
    a = pilot.summarize_suite(_full(), "A", INC, CHA)
    only_one_c = _results({("C", INC): C_INC[:1], ("C", CHA): C_CHA[:1]})
    c = pilot.summarize_suite(only_one_c, "C", INC, CHA)
    assert c.diff_sd is None
    assert pilot.project_b_sd((a, c)) is None
    assert pilot.project_b_sd((a,)) is None
    assert pilot.decide_b(pilot.project_b_sd((a, c))) == "NO-GO"


# --------------------------------------------------------------------------- knobs


@pytest.mark.parametrize(
    ("mean", "action"),
    [(0.81, "harder"), (0.80, "keep"), (0.30, "keep"), (0.29, "easier"), (None, "no data")],
)
def test_knob_action_band(mean: float | None, action: str) -> None:
    assert (pilot.KNOB_HIGH, pilot.KNOB_LOW) == (0.80, 0.30)
    assert pilot.knob_action(mean) == action


def test_family_rows_ignore_incumbent_scores_for_knob_action() -> None:
    # Incumbent saturates H1 and fails H2; the challenger sits in the band on H1 and fails H2.
    inc = [(("H1", "0"), 1.0, 1.0), (("H1", "1"), 1.0, 1.0), (("H2", "0"), 0.0, 1.0)]
    cha = [(("H1", "0"), 0.5, 1.0), (("H1", "1"), 0.5, 1.0), (("H2", "0"), 0.0, 1.0)]
    rows = pilot.family_rows(
        _results({("A", INC): inc, ("A", CHA): cha}), incumbent=INC, challenger=CHA
    )
    by = {r.family: r for r in rows}
    assert by["H1"].incumbent_mean == pytest.approx(1.0)
    assert by["H1"].challenger_mean == pytest.approx(0.5)
    assert by["H1"].knob_action == "keep"  # NOT "harder", which the incumbent would give
    assert by["H2"].knob_action == "easier"


def test_family_rows_no_challenger_data_is_no_data() -> None:
    rows = pilot.family_rows(
        _results({("A", INC): [(("H3", "0"), 1.0, 1.0)]}), incumbent=INC, challenger=CHA
    )
    assert [(r.family, r.challenger_mean, r.knob_action) for r in rows] == [
        ("H3", None, "no data")
    ]


# --------------------------------------------------------------------------- missing


def test_missing_keys_counted_never_imputed() -> None:
    inc = [*C_INC, (("1011", "128k"), 1.0, 10.0)]  # the challenger has no record for 1011
    cha = [*C_CHA, (("1002", "64k"), 1.0, 10.0)]  # incumbent has no record for 1002
    s = pilot.summarize_suite(_results({("C", INC): inc, ("C", CHA): cha}), "C", INC, CHA)
    assert s.n_paired == 3
    assert s.missing == 2
    d = stats.paired_diff(_scores(C_INC, "C"), _scores(C_CHA, "C"))
    assert s.diff_sd == pytest.approx(d.sd)


def test_suite_missing_for_one_arm_is_zero_paired() -> None:
    s = pilot.summarize_suite(_results({("C", INC): C_INC}), "C", INC, CHA)
    assert (s.n_paired, s.diff_sd, s.n_required) == (0, None, None)
    assert s.missing == len(C_INC)
    assert s.s_per_item[CHA] is None


# --------------------------------------------------------------------------- output


def test_to_json_is_stable_rounded_and_carries_the_decision() -> None:
    s = pilot.summarize_results(_full(), incumbent=INC, challenger=CHA)
    text = pilot.to_json(s)
    assert text.endswith("}\n")
    data = json.loads(text)
    assert data["b_decision"] == s.b_decision
    assert data["rules"]["b_sd_sources"] == ["A", "C"]
    assert data["rules"]["b_sd_threshold"] == 0.35
    assert pilot.to_json(s) == text
    for suite in data["suites"]:
        if suite["diff_sd"] is not None:
            assert round(suite["diff_sd"], 4) == suite["diff_sd"]


def test_texts_name_the_challenger_role_not_a_model() -> None:
    # Re-pre-registration after attempt 1: the challenger is the code-mode preset, not pi.
    assert "from the challenger arm only" in pilot.KNOB_RULE_TEXT
    s = pilot.summarize_results(_full(), incumbent=INC, challenger=CHA)
    md = pilot.render_markdown(s)
    data = json.loads(pilot.to_json(s))
    assert {"family", "challenger_mean", "incumbent_mean", "knob_action"} == set(
        data["families"][0]
    )
    assert f"- challenger (evaluated arm): `{CHA}`" in md
    assert "| Family | challenger mean | incumbent mean | knob action |" in md
    for text in (md, pilot.KNOB_RULE_TEXT, pilot.B_RULE_TEXT, pilot.__doc__ or ""):
        assert not re.search(r"\bpi\b", text), text


def test_render_markdown_contains_rule_text_and_both_tables() -> None:
    s = pilot.summarize_results(_full(), incumbent=INC, challenger=CHA)
    md = pilot.render_markdown(s)
    assert pilot.B_RULE_TEXT in md
    assert pilot.KNOB_RULE_TEXT in md
    assert "max(" in pilot.B_RULE_TEXT
    assert "| Suite |" in md
    assert "| Family |" in md
    assert f"**{s.b_decision}**" in md
    for fam in ("H1", "H2"):
        assert f"| {fam} |" in md


# --------------------------------------------------------------------------- CLI


def _write_dir(hard: Path) -> None:
    for (suite, arm), rows in {
        ("A", INC): A_INC,
        ("A", CHA): A_CHA,
        ("C", INC): C_INC,
        ("C", CHA): C_CHA,
    }.items():
        write_hard_results(hard, _stamp(suite, arm), [_item(suite, k, s, d) for k, s, d in rows])


def test_summarize_check_detects_drift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hard = tmp_path / "hard"
    _write_dir(hard)
    args = ["summarize", "--hard", str(hard), "--incumbent", INC, "--challenger", CHA]
    args += ["--out", str(tmp_path)]
    assert harness_main(args) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("summary ok B=")
    assert " sd_A=" in last
    assert " sd_C=" in last
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "summary.md").is_file()
    assert harness_main([*args, "--check"]) == 0
    # Edit one score: the committed summary no longer reproduces.
    f = hard / f"hard_C_{CHA}.json"
    data = json.loads(f.read_text())
    item = data["items"][0]
    item["passed"], item["score"] = 3, 1.0
    f.write_text(json.dumps(data))
    before = (tmp_path / "summary.json").read_text()
    assert harness_main([*args, "--check"]) == 1
    assert (tmp_path / "summary.json").read_text() == before  # --check never writes
    assert "DRIFT" in capsys.readouterr().out
