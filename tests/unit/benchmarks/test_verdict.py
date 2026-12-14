"""Tests for the pre-registered Qwen4 retune verdict (gpumod-bqt2.3, item 1).

The rule is the q545 rule unchanged (PASS, Tc, Ta, cases 1-3; the incumbent wins
ties) plus two eligibility conditions for ADOPT: E1 (AgentWorld mean >= the
incumbent's) and E2 (ctx >= the floor, a passing 0.1/0.5/0.9 needle and >= 1000 MiB
free, read only from the arm's adopted ``smoke/probes.jsonl`` row).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from gpumod.benchmarks import verdict as v
from gpumod.benchmarks.verdict import (
    ArmMetrics,
    ProbeRow,
    _eligibility_reasons,
    _speed_reasons,
    decide,
    load_arm,
    main,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_Q545 = _REPO_ROOT / "docs" / "benchmarks" / "20261204_qwen4_35b_a3b_vs_qwen38pi"

PI = "qwen38-27b-pi-q4xl-mtp-nb"
Q = "qwen4-35b-a3b-iq4xs-low"
Q2 = "qwen4-35b-a3b-iq4xs-e8"


def _arm(
    arm_id: str = Q,
    *,
    passed: bool = True,
    tc: float = 5.0,
    ta: float = 30.0,
    aw_mean: float = 60.0,
    coding_mean: float | None = None,
    ctx: int | None = 212992,
    vram_free_mb: int | None = 1154,
    needles_ok: bool | None = True,
    levels_total: int = 75,
    probe_note: str | None = None,
) -> ArmMetrics:
    return ArmMetrics(
        id=arm_id,
        passed=passed,
        min_score=100 if passed else 85,
        levels_passed=levels_total if passed else levels_total - 1,
        levels_total=levels_total,
        tc=tc,
        ta=ta,
        aw_mean=aw_mean,
        coding_mean=coding_mean if coding_mean is not None else (100.0 if passed else 99.0),
        ctx=ctx,
        vram_free_mb=vram_free_mb,
        needles_ok=needles_ok,
        probe_note=probe_note,
    )


def _pi(**kw: Any) -> ArmMetrics:
    base: dict[str, Any] = {
        "passed": False,
        "tc": 6.24,
        "ta": 37.3,
        "aw_mean": 57.5,
        "ctx": None,
        "vram_free_mb": None,
        "needles_ok": None,
    }
    base.update(kw)
    return _arm(PI, **base)


RERUN = f"{PI}@rerun"


# ---------------------------------------------------------------------------
# decide(): the q545 core + the operator rulings of 2026-12-06 (Q1-Q4)
# ---------------------------------------------------------------------------


def test_neither_passes_keeps_incumbent() -> None:
    out = decide(_pi(passed=False), [_arm(passed=False)])
    assert out.verdict == "KEEP"
    assert out.winner == PI


def test_only_challenger_passes_adopts_when_aw_and_ctx_ok() -> None:
    # Q2: pi fails + an adoptable passer -> BLOCKED until pi is re-run once; if the
    # re-run fails too, the adoptable passer wins.
    blocked = decide(_pi(passed=False), [_arm(passed=True)])
    assert blocked.verdict == "BLOCKED"
    assert blocked.winner is None
    assert blocked.arms[Q].eligible is True
    assert blocked.arms[Q].reasons == []

    out = decide(_pi(passed=False), [_arm(passed=True)], incumbent_rerun=_pi(passed=False))
    assert out.verdict == "ADOPT"
    assert out.winner == Q
    assert out.incumbent == PI
    assert RERUN in out.arms


def test_only_challenger_passes_but_aw_below_pi_keeps() -> None:
    out = decide(_pi(passed=False, aw_mean=57.5), [_arm(passed=True, aw_mean=57.4)])
    assert out.verdict == "KEEP"
    assert out.winner == PI
    assert out.arms[Q].eligible is False
    assert any(r.startswith("E1") for r in out.arms[Q].reasons)


def test_e1_equal_aw_is_enough() -> None:
    out = decide(_pi(aw_mean=57.5), [_arm(aw_mean=57.5)])
    assert out.arms[Q].eligible is True


def test_challenger_ctx_below_floor_keeps() -> None:
    out = decide(_pi(passed=False), [_arm(passed=True, ctx=131071)])
    assert out.verdict == "KEEP"
    assert out.arms[Q].eligible is False
    assert any(r.startswith("E2") and "131071" in r for r in out.arms[Q].reasons)


def test_ctx_floor_is_a_parameter() -> None:
    out = decide(_pi(), [_arm(ctx=98304)], ctx_floor=65536)
    assert out.arms[Q].eligible is True
    assert out.ctx_floor == 65536


@pytest.mark.parametrize(
    ("vram_free_mb", "needles_ok"),
    [(999, True), (1154, False), (1154, None), (None, True)],
)
def test_e2_needs_vram_floor_and_needles(
    vram_free_mb: int | None, needles_ok: bool | None
) -> None:
    out = decide(_pi(), [_arm(vram_free_mb=vram_free_mb, needles_ok=needles_ok)])
    assert out.verdict == "KEEP"
    assert any(r.startswith("E2") for r in out.arms[Q].reasons)


def test_only_incumbent_fails_challenger_fails_blocked_semantics() -> None:
    # Q1/Q2: BLOCKED needs pi to fail AND at least one ADOPTABLE passer
    # (PASS + E1 + E2). A passing challenger that fails E1 or E2 never blocks.
    blocked = decide(_pi(passed=False), [_arm(Q, passed=True), _arm(Q2, passed=False)])
    assert blocked.verdict == "BLOCKED"
    assert blocked.winner is None

    e1_only = decide(_pi(passed=False), [_arm(Q, passed=True, aw_mean=10.0)])
    assert e1_only.verdict == "KEEP"


def test_blocked_ignores_e2_ineligible_passers_screen_case() -> None:
    # Screen futility case: pi drops one of 25 levels, two Strata arms go 25/25
    # but fail E2 -> KEEP, which agrees with the futility stop.
    pi = _pi(passed=False, levels_total=25)
    strata = [
        _arm("qwen4-35b-a3b-strata-bal", levels_total=25, ctx=98304),
        _arm("qwen4-35b-a3b-strata-bal-loop", levels_total=25, ctx=None),
    ]
    out = decide(pi, strata)
    assert out.verdict == "KEEP"
    assert out.winner == PI
    assert all(not out.arms[a.id].eligible for a in strata)


def test_three_challengers_mixed() -> None:
    q3 = "qwen4-35b-a3b-iq4nl-e8"
    chs = [
        _arm(Q, passed=True, aw_mean=10.0),  # passes, fails E1
        _arm(Q2, passed=False),  # fails PASS
        _arm(q3, passed=True),  # adoptable
        _arm("qwen4-35b-a3b-strata-bal", passed=True, ctx=65536),  # fails E2
    ]
    assert decide(_pi(passed=False), chs).verdict == "BLOCKED"
    out = decide(_pi(passed=False), chs, incumbent_rerun=_pi(passed=False))
    assert (out.verdict, out.winner) == ("ADOPT", q3)


def test_rerun_passes_decides_normally_with_rerun_as_incumbent() -> None:
    pi = _pi(passed=False, tc=10.0, ta=20.0)
    fast = decide(pi, [_arm(tc=9.0, ta=20.0)], incumbent_rerun=_pi(passed=True, tc=10.0, ta=20.0))
    assert (fast.verdict, fast.winner) == ("ADOPT", Q)
    slow = decide(pi, [_arm(tc=9.6, ta=20.0)], incumbent_rerun=_pi(passed=True, tc=10.0, ta=20.0))
    assert (slow.verdict, slow.winner) == ("KEEP", PI)
    assert slow.arms[RERUN].passed is True
    assert slow.arms[PI].passed is False


def test_rerun_never_blocks_twice() -> None:
    out = decide(_pi(passed=False), [_arm(Q), _arm(Q2)], incumbent_rerun=_pi(passed=False))
    assert out.verdict == "ADOPT"


def test_rerun_only_when_incumbent_failed() -> None:
    with pytest.raises(ValueError, match="re-run"):
        decide(_pi(passed=True), [_arm()], incumbent_rerun=_pi(passed=True))


def test_rerun_refused_when_the_verdict_was_not_blocked() -> None:
    # Review finding (2026-12-06): a re-run must not turn a KEEP into an ADOPT by
    # lowering the E1 bar. pi fails, the only passer is E1-ineligible -> KEEP.
    pi, ch = _pi(passed=False, aw_mean=57.5), _arm(aw_mean=55.0)
    assert decide(pi, [ch]).verdict == "KEEP"
    with pytest.raises(ValueError, match="BLOCKED"):
        decide(pi, [ch], incumbent_rerun=_pi(passed=False, aw_mean=50.0))


def test_e1_after_rerun_compares_with_the_original_incumbent_aw() -> None:
    pi = _pi(passed=False, aw_mean=57.5)
    chs = [_arm(Q, aw_mean=58.0), _arm(Q2, aw_mean=55.0, coding_mean=100.0, tc=1.0)]
    assert decide(pi, chs).verdict == "BLOCKED"
    out = decide(pi, chs, incumbent_rerun=_pi(passed=False, aw_mean=50.0))
    assert (out.verdict, out.winner) == ("ADOPT", Q)
    assert out.arms[Q2].eligible is False
    assert any("57.5" in r for r in out.arms[Q2].reasons)


def test_incumbent_passes_challenger_fails_keeps() -> None:
    out = decide(_pi(passed=True), [_arm(passed=False)])
    assert out.verdict == "KEEP"
    assert out.winner == PI


def test_both_pass_adopt_requires_tc_below_095_and_ta_within_105() -> None:
    pi = _pi(passed=True, tc=10.0, ta=20.0)
    assert decide(pi, [_arm(tc=9.4, ta=20.9)]).verdict == "ADOPT"
    assert decide(pi, [_arm(tc=9.6, ta=10.0)]).verdict == "KEEP"
    assert decide(pi, [_arm(tc=5.0, ta=21.1)]).verdict == "KEEP"


def test_both_pass_tie_keeps_incumbent() -> None:
    pi = _pi(passed=True, tc=10.0, ta=20.0)
    out = decide(pi, [_arm(tc=0.95 * 10.0, ta=20.0)])
    assert out.verdict == "KEEP"
    assert any("Tc" in r for r in out.arms[Q].reasons)


def test_both_pass_fast_but_ineligible_keeps() -> None:
    pi = _pi(passed=True, tc=10.0, ta=20.0)
    out = decide(pi, [_arm(tc=5.0, ta=10.0, ctx=65536)])
    assert out.verdict == "KEEP"


def test_qualifying_challengers_ranked_by_screen_promotion_order() -> None:
    # Q3: levels, coding mean, AgentWorld mean, then Tc -- not lowest Tc alone.
    pi = _pi(passed=True, tc=10.0, ta=20.0)
    aw_wins = decide(pi, [_arm(Q, tc=9.0, ta=20.0, aw_mean=70.0), _arm(Q2, tc=8.0, ta=20.0)])
    assert aw_wins.winner == Q
    tc_breaks_tie = decide(pi, [_arm(Q, tc=9.0, ta=20.0), _arm(Q2, tc=8.0, ta=20.0)])
    assert tc_breaks_tie.winner == Q2


def test_rank_key_order() -> None:
    a = _arm(Q, coding_mean=100.0, aw_mean=10.0, tc=9.0)
    b = _arm(Q2, coding_mean=99.0, aw_mean=90.0, tc=1.0)
    assert v.rank_key(a) > v.rank_key(b)  # coding mean before AW and Tc
    c = _arm(Q, aw_mean=60.0, tc=9.0)
    d = _arm(Q2, aw_mean=60.0, tc=8.0)
    assert v.rank_key(d) > v.rank_key(c)  # Tc last, lower is better


def test_rerun_fails_best_adoptable_by_rank() -> None:
    chs = [_arm(Q, tc=3.0), _arm(Q2, tc=9.0, aw_mean=80.0)]
    out = decide(_pi(passed=False), chs, incumbent_rerun=_pi(passed=False))
    assert out.winner == Q2


def test_incumbent_is_not_subject_to_e2() -> None:
    out = decide(_pi(passed=True, ctx=None), [_arm(passed=False)])
    assert out.arms[PI].eligible is True
    assert not any(r.startswith("E2") for r in out.arms[PI].reasons)


# ---------------------------------------------------------------------------
# load_arm(): result JSONs + adopted probe rows
# ---------------------------------------------------------------------------


def test_load_arm_computes_tc_ta_from_q545_files() -> None:
    m = load_arm(_Q545, PI, [])
    assert m.tc == pytest.approx(6.24, abs=0.005)
    assert m.ta == pytest.approx(37.29, abs=0.005)
    assert m.min_score == 85
    assert (m.levels_passed, m.levels_total) == (74, 75)
    assert m.aw_mean == pytest.approx(57.5)
    assert m.passed is False


def test_decide_reproduces_q545_keep_on_committed_files() -> None:
    """The rule is unchanged: q545's committed results still give KEEP pi."""
    arms = [
        load_arm(_Q545, a, []) for a in (PI, "qwen4-35b-a3b-iq4xs-nothink", "qwen4-35b-a3b-iq4xs")
    ]
    out = decide(arms[0], arms[1:])
    assert out.verdict == "KEEP"
    assert out.winner == PI


def _coding(levels: list[list[bool]], *, min_score: int | None = None) -> dict[str, Any]:
    iters = [
        {
            "iteration": i + 1,
            "levels": [
                {"level": j + 1, "duration_seconds": 2.0, "validation": {"passed": ok}}
                for j, ok in enumerate(it)
            ],
        }
        for i, it in enumerate(levels)
    ]
    lowest = min_score if min_score is not None else (100 if all(map(all, levels)) else 80)
    return {"iterations": iters, "summary": {"stats": {"mean": 99.0, "min": lowest}}}


def _aw(mean: float = 60.0, gen: tuple[float, ...] = (10.0, 20.0)) -> dict[str, Any]:
    return {
        "n_scored": len(gen),
        "summary": {"overall": {"mean": mean, "n": len(gen)}},
        "records": [{"gen_seconds": g} for g in gen],
    }


def _write_arm(d: Path, arm_id: str, coding: dict[str, Any], aw: dict[str, Any]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"result_{arm_id}.json").write_text(json.dumps(coding))
    (d / f"result_agentworld_{arm_id}.json").write_text(json.dumps(aw))


def _adopted(arm_id: str = Q, **kw: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "arm_id": arm_id,
        "engine": "llamacpp",
        "status": "ok",
        "adopted": True,
        "ctx": 212992,
        "vram_free_mb": 1154,
        "needles": [{"depth": d, "found": True} for d in (0.1, 0.5, 0.9)],
    }
    row.update(kw)
    return row


def test_pass_rule_counts_present_levels(tmp_path: Path) -> None:
    # Screen: 5 iterations x 5 levels = 25. Final: 15 x 5 = 75. Never a fixed 75.
    _write_arm(tmp_path, "screen", _coding([[True] * 5] * 5), _aw())
    screen = load_arm(tmp_path, "screen", [])
    assert (screen.passed, screen.levels_passed, screen.levels_total) == (True, 25, 25)

    _write_arm(tmp_path, "final", _coding([[True] * 5] * 15), _aw())
    final = load_arm(tmp_path, "final", [])
    assert (final.passed, final.levels_passed, final.levels_total) == (True, 75, 75)

    _write_arm(tmp_path, "miss", _coding([[True] * 5] * 4 + [[True] * 4 + [False]]), _aw())
    miss = load_arm(tmp_path, "miss", [])
    assert (miss.passed, miss.levels_passed, miss.levels_total) == (False, 24, 25)


def test_pass_needs_min_100(tmp_path: Path) -> None:
    _write_arm(tmp_path, "a", _coding([[True] * 5] * 5, min_score=95), _aw())
    assert load_arm(tmp_path, "a", []).passed is False


def test_no_levels_raises(tmp_path: Path) -> None:
    _write_arm(
        tmp_path, "a", {"iterations": [], "summary": {"stats": {"mean": 0, "min": 100}}}, _aw()
    )
    with pytest.raises(ValueError, match="no coding levels"):
        load_arm(tmp_path, "a", [])


def test_e2_reads_adopted_probe_row(tmp_path: Path) -> None:
    _write_arm(tmp_path, Q, _coding([[True] * 5] * 5), _aw())
    rows = [
        ProbeRow.model_validate(r)
        for r in (
            _adopted(Q, adopted=False, ctx=262144, vram_free_mb=515),  # rejected rung
            _adopted(Q, ctx=196608, vram_free_mb=1300),
            {"label": "r0_c160k", "status": "load_fail", "ctx": 163840, "vram_free_mb": 1},
        )
    ]
    m = load_arm(tmp_path, Q, rows)
    assert (m.ctx, m.vram_free_mb, m.needles_ok) == (196608, 1300, True)

    partial = [ProbeRow.model_validate(_adopted(Q, needles=[{"depth": 0.1, "found": True}]))]
    assert load_arm(tmp_path, Q, partial).needles_ok is False

    # No adopted row -> no E2 data -> ineligible with a reason.
    none = load_arm(tmp_path, Q, [])
    assert (none.ctx, none.vram_free_mb, none.needles_ok) == (None, None, None)
    out = decide(_pi(), [none])
    assert out.arms[Q].eligible is False
    assert any("no adopted probe row" in r for r in out.arms[Q].reasons)

    # An abandoned row -> ineligible, and the reason names the abandonment.
    ab = [ProbeRow.model_validate({"arm_id": Q, "status": "abandoned", "reason": "OOM at 8K"})]
    abandoned = load_arm(tmp_path, Q, ab)
    assert abandoned.ctx is None
    out = decide(_pi(), [abandoned])
    assert out.verdict == "KEEP"
    assert any("abandoned" in r and "OOM at 8K" in r for r in out.arms[Q].reasons)


def test_two_adopted_rows_is_an_error(tmp_path: Path) -> None:
    _write_arm(tmp_path, Q, _coding([[True] * 5] * 5), _aw())
    rows = [ProbeRow.model_validate(_adopted(Q)), ProbeRow.model_validate(_adopted(Q))]
    with pytest.raises(ValueError, match="adopted"):
        load_arm(tmp_path, Q, rows)


def test_e2_requires_adopted_row_status_ok(tmp_path: Path) -> None:
    _write_arm(tmp_path, Q, _coding([[True] * 5] * 5), _aw())
    rows = [ProbeRow.model_validate(_adopted(Q, status="vram_floor"))]
    m = load_arm(tmp_path, Q, rows)
    assert m.ctx is None
    out = decide(_pi(), [m])
    assert any("E2" in r and "vram_floor" in r for r in out.arms[Q].reasons)


def test_e2_needles_must_be_at_the_rows_ctx(tmp_path: Path) -> None:
    _write_arm(tmp_path, Q, _coding([[True] * 5] * 5), _aw())
    needles = [{"depth": d, "found": True, "ctx": 196608} for d in (0.1, 0.5, 0.9)]
    rows = [ProbeRow.model_validate(_adopted(Q, ctx=212992, needles=needles))]
    assert load_arm(tmp_path, Q, rows).needles_ok is False
    same = [{**n, "ctx": 212992} for n in needles]
    rows = [ProbeRow.model_validate(_adopted(Q, ctx=212992, needles=same))]
    assert load_arm(tmp_path, Q, rows).needles_ok is True


def test_load_arm_reads_coding_mean(tmp_path: Path) -> None:
    _write_arm(tmp_path, Q, _coding([[True] * 5] * 5), _aw())
    assert load_arm(tmp_path, Q, []).coding_mean == 99.0


def test_missing_result_key_raises_clear_error(tmp_path: Path) -> None:
    bad = _coding([[True] * 5] * 5)
    del bad["summary"]["stats"]["min"]
    _write_arm(tmp_path, Q, bad, _aw())
    with pytest.raises(ValidationError, match=r"summary\.stats\.min"):
        load_arm(tmp_path, Q, [])


# ---------------------------------------------------------------------------
# CLI: --write / --check / --from-verdict, pinned verdict.json schema
# ---------------------------------------------------------------------------


_TOP_KEYS = {
    "verdict",
    "winner",
    "incumbent",
    "challengers",
    "ctx_floor",
    "rule",
    "probes",
    "arms",
}
_ARM_KEYS = {
    "passed",
    "min_score",
    "levels_passed",
    "levels_total",
    "tc",
    "ta",
    "aw_mean",
    "ctx",
    "vram_free_mb",
    "needles_ok",
    "eligible",
    "reasons",
}


@pytest.fixture(autouse=True)
def _in_tmp_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # verdict.json stores paths relative to the cwd; run every test from tmp_path.
    monkeypatch.chdir(tmp_path)


def _bench(tmp_path: Path) -> tuple[Path, Path]:
    # pi drops one of 25 levels, Q passes with E1 + E2, Q2 fails and was abandoned.
    d = Path("bench")
    _write_arm(d / "rerun", PI, _coding([[True] * 5] * 4 + [[True] * 3 + [False] * 2]), _aw(50.0))
    _write_arm(d, PI, _coding([[True] * 5] * 4 + [[True] * 4 + [False]]), _aw(57.5))
    _write_arm(d, Q, _coding([[True] * 5] * 5), _aw(60.0, (8.0, 9.0)))
    _write_arm(d, Q2, _coding([[True] * 5] * 4 + [[False] * 5]), _aw(40.0))
    probes = d / "smoke" / "probes.jsonl"
    probes.parent.mkdir(parents=True)
    probes.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                _adopted(Q),
                {"arm_id": Q2, "status": "abandoned", "reason": "needle miss at 0.9"},
            )
        )
        + "\n"
    )
    return d, probes


def _write_args(d: Path, probes: Path, out: Path) -> list[str]:
    return [
        "--results-dir",
        str(d),
        "--probes",
        str(probes),
        "--incumbent",
        PI,
        "--challenger",
        Q,
        "--challenger",
        Q2,
        "--write",
        str(out),
    ]


def test_verdict_json_schema(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main(_write_args(d, probes, out)) == 0

    data = json.loads(out.read_text())
    assert set(data) == _TOP_KEYS
    assert data["rule"] == "q545+E1+E2"
    assert data["ctx_floor"] == 131072
    assert data["incumbent"] == PI
    assert data["challengers"] == [Q, Q2]
    assert data["probes"] == "bench/smoke/probes.jsonl"
    assert set(data["arms"]) == {PI, Q, Q2}
    for arm in data["arms"].values():
        assert set(arm) == _ARM_KEYS
    # pi fails, Q is an adoptable passer -> BLOCKED until pi is re-run (Q2).
    assert data["verdict"] == "BLOCKED"
    assert data["winner"] is None
    assert data["arms"][Q2]["eligible"] is False
    assert any("abandoned" in r for r in data["arms"][Q2]["reasons"])
    assert data["arms"][Q]["ctx"] == 212992
    assert data["arms"][PI]["levels_total"] == 25


def test_cli_from_verdict_roundtrip(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main(_write_args(d, probes, out)) == 0

    args = ["--results-dir", str(d), "--probes", str(probes)]
    assert main([*args, "--from-verdict", str(out), "--check", str(out)]) == 0


def test_cli_from_verdict_defaults_probes_to_the_file(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main(_write_args(d, probes, out)) == 0
    assert main(["--results-dir", str(d), "--from-verdict", str(out), "--check", str(out)]) == 0


def test_cli_check_mismatch_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main(_write_args(d, probes, out)) == 0
    data = json.loads(out.read_text())
    data["verdict"] = "KEEP"
    out.write_text(json.dumps(data))

    args = ["--results-dir", str(d), "--probes", str(probes)]
    assert main([*args, "--from-verdict", str(out), "--check", str(out)]) == 1
    assert "verdict" in capsys.readouterr().err


def test_cli_check_rejects_unpinned_keys(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main(_write_args(d, probes, out)) == 0
    data = json.loads(out.read_text())
    data["extra"] = 1
    out.write_text(json.dumps(data))
    args = ["--results-dir", str(d), "--probes", str(probes)]
    assert main([*args, "--from-verdict", str(out), "--check", str(out)]) != 0


def test_cli_requires_ids_without_from_verdict(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["--results-dir", str(d), "--probes", str(probes)])
    assert exc.value.code == 2


def test_cli_write_and_check_are_exclusive(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main([*_write_args(d, probes, tmp_path / "a.json"), "--check", "b.json"])
    assert exc.value.code == 2


def test_cli_missing_result_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d, probes = _bench(tmp_path)
    args = _write_args(d, probes, tmp_path / "v.json")
    args[args.index(Q2)] = "no-such-arm"
    assert main(args) == 2
    assert "no-such-arm" in capsys.readouterr().err


def test_cli_probes_default_under_results_dir(tmp_path: Path) -> None:
    d, _ = _bench(tmp_path)
    out = tmp_path / "v.json"
    args = ["--results-dir", str(d), "--incumbent", PI, "--challenger", Q, "--write", str(out)]
    assert main(args) == 0
    assert json.loads(out.read_text())["probes"] == "bench/smoke/probes.jsonl"


def test_cli_incumbent_rerun_fails_again_adopts(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main([*_write_args(d, probes, out), "--incumbent-rerun", str(d / "rerun")]) == 0
    data = json.loads(out.read_text())
    assert (data["verdict"], data["winner"]) == ("ADOPT", Q)
    assert data["incumbent_rerun"] == "bench/rerun"
    assert data["arms"][f"{PI}@rerun"]["levels_passed"] == 23
    assert data["arms"][f"{PI}@rerun"]["aw_mean"] == 50.0
    # --from-verdict re-reads the re-run dir too.
    args = ["--results-dir", str(d), "--from-verdict", str(out), "--check", str(out)]
    assert main(args) == 0


def test_cli_rerun_without_agentworld_reuses_the_original(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    (d / "rerun" / f"result_agentworld_{PI}.json").unlink()
    out = tmp_path / "verdict.json"
    assert main([*_write_args(d, probes, out), "--incumbent-rerun", str(d / "rerun")]) == 0
    assert json.loads(out.read_text())["arms"][f"{PI}@rerun"]["aw_mean"] == 57.5


def test_cli_absolute_path_inside_cwd_is_stored_relative(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "v.json"
    assert main(_write_args(d, probes.resolve(), out)) == 0
    assert json.loads(out.read_text())["probes"] == "bench/smoke/probes.jsonl"


def test_cli_refuses_absolute_path_outside_cwd(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    d, probes = _bench(tmp_path)
    elsewhere = tmp_path_factory.mktemp("elsewhere") / "probes.jsonl"
    elsewhere.write_text(probes.read_text())
    assert main(_write_args(d, elsewhere, tmp_path / "v.json")) == 2
    assert "outside" in capsys.readouterr().err


def test_cli_refuses_relative_path_outside_cwd(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d, probes = _bench(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-probes.jsonl"
    outside.write_text(probes.read_text())
    rel = Path("..") / outside.name
    assert main(_write_args(d, rel, tmp_path / "v.json")) == 2
    assert "outside" in capsys.readouterr().err


def test_no_hardcoded_strata_ctx_in_module() -> None:
    src = Path(v.__file__).read_text()
    for ctx in ("262144", "196608", "98304", "65536"):
        assert ctx not in src


# ---------------------------------------------------------------------------
# Protocol uniformity in the CLI (gpumod-n40t.1)
# ---------------------------------------------------------------------------


def _stamp_arm(d: Path, arm_id: str, protocol_hash: str, *, aw: bool = True) -> None:
    """Retro-stamp an already-written arm's result files with a protocol hash."""
    p = d / f"result_{arm_id}.json"
    data = json.loads(p.read_text())
    data["protocol"] = {"hash": protocol_hash}
    p.write_text(json.dumps(data))
    if aw:
        p = d / f"result_agentworld_{arm_id}.json"
        data = json.loads(p.read_text())
        data["protocol"] = {"hash": protocol_hash}
        p.write_text(json.dumps(data))


def test_mixed_protocol_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d, probes = _bench(tmp_path)
    _stamp_arm(d, Q, "h1")
    out = tmp_path / "verdict.json"
    assert main(_write_args(d, probes, out)) == 2
    err = capsys.readouterr().err
    assert "mixed protocol stamps" in err
    assert str(d / f"result_{Q}.json") in err


def test_mixed_protocol_override_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d, probes = _bench(tmp_path)
    _stamp_arm(d, Q, "h1")
    out = tmp_path / "verdict.json"
    args = [*_write_args(d, probes, out), "--allow-mixed-protocol", "operator ruled"]
    assert main(args) == 0
    data = json.loads(out.read_text())
    assert data["protocol"]["hash"] is None
    assert data["protocol"]["override"]["reason"] == "operator ruled"
    # The check path reproduces the recorded override.
    check = [
        "--results-dir",
        str(d),
        "--from-verdict",
        str(out),
        "--check",
        str(out),
        "--allow-mixed-protocol",
        "operator ruled",
    ]
    assert main(check) == 0


def test_mixed_protocol_conflicting_hashes_refused(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    _stamp_arm(d, Q, "h1")
    _stamp_arm(d, Q2, "h2")
    out = tmp_path / "verdict.json"
    assert main(_write_args(d, probes, out)) == 2


def test_mixed_protocol_uniform_records_hash_without_override(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    for arm_id in (PI, Q, Q2):
        _stamp_arm(d, arm_id, "h1")
    out = tmp_path / "verdict.json"
    assert main(_write_args(d, probes, out)) == 0
    data = json.loads(out.read_text())
    assert data["protocol"] == {"hash": "h1", "override": None}


def test_legacy_results_unchanged_output(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main(_write_args(d, probes, out)) == 0
    data = json.loads(out.read_text())
    # Every result legacy (no stamps) -> no protocol key in verdict.json.
    assert "protocol" not in data


# ---------------------------------------------------------------------------
# ru5q rule preset (gpumod-ru5q): AW allowance 10, inclusive 2x speed caps,
# knowledge arms measured but never adoptable
# ---------------------------------------------------------------------------


RU5Q = "ru5q:25/25+AW>=pi-10+Tc<=2x+Ta<=2x"
S2 = "qwen38-27b-pi-q4xl-mtp-xhigh"


def _ru5q_args(d: Path, probes: Path, out: Path) -> list[str]:
    args = [
        "--results-dir",
        str(d),
        "--probes",
        str(probes),
        "--rule",
        RU5Q,
        "--knowledge-arm",
        S2,
    ]
    return [*args, *_write_args(d, probes, out)]


def test_ru5q_allowance_10_and_inclusive_2x_caps() -> None:
    pi = _pi(aw_mean=60.0, tc=10.0, ta=10.0)
    # AW 50.0 == pi - 10: at the bar, adoptable; 49.9 is not.
    assert decide(pi, [_arm(aw_mean=50.0)], rule=RU5Q).verdict == "BLOCKED"
    assert "E1:" in " ".join(_eligibility_reasons(_arm(aw_mean=49.9), pi, 131072, RU5Q))
    # Inclusive caps: Tc == 2x and Ta == 2x both pass.
    out = decide(
        _pi(passed=False),
        [_arm(passed=True, tc=20.0, ta=20.0, aw_mean=55.0, ctx=131072, vram_free_mb=1000)],
        rule=RU5Q,
        incumbent_rerun=_pi(passed=False, tc=10.0, ta=10.0),
    )
    assert out.verdict == "ADOPT"
    # Just over one cap against a passing incumbent: not adoptable.
    out = decide(
        _pi(passed=True, tc=10.0, ta=10.0),
        [_arm(passed=True, tc=20.1, ta=20.0, aw_mean=55.0, ctx=131072, vram_free_mb=1000)],
        rule=RU5Q,
    )
    assert out.verdict == "KEEP"
    assert "not <= 2.0 x" in " ".join(out.arms[Q].reasons)


def test_ru5q_q545_defaults_unchanged() -> None:
    pi = _pi(aw_mean=60.0, tc=10.0, ta=10.0)
    # Default rule: AW 59.9 < 60 fails E1; under ru5q it is inside the allowance.
    assert "E1:" in " ".join(_eligibility_reasons(_arm(aw_mean=59.9), pi, 131072))
    assert _eligibility_reasons(_arm(aw_mean=59.9), pi, 131072, RU5Q) == []
    # q545's Tc is strict < 0.95: equal 0.95 fails there, passes the ru5q <= 2x cap.
    assert _speed_reasons(_arm(tc=9.5, ta=20.0), pi) != []
    assert _speed_reasons(_arm(tc=9.5, ta=20.0), pi, RU5Q) == []


def test_knowledge_arm_never_adoptable_even_when_it_wins() -> None:
    pi = _pi(passed=True, tc=10.0, ta=10.0, aw_mean=60.0)
    out = decide(
        pi,
        [_arm(S2, passed=True, tc=1.0, ta=1.0, aw_mean=90.0, ctx=131072, vram_free_mb=2000)],
        rule=RU5Q,
        knowledge_arms=[S2],
    )
    assert out.verdict == "KEEP"
    assert out.winner == PI
    assert out.arms[S2].eligible is False
    assert "KNOWLEDGE arm (pre-registered): never adoptable" in out.arms[S2].reasons


def test_ru5q_cli_writes_and_reproduces(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main(_ru5q_args(d, probes, out)) == 0
    data = json.loads(out.read_text())
    assert data["rule"] == RU5Q
    # --from-verdict restores the rule and the knowledge arms; passing one again is accepted.
    check = [
        "--results-dir",
        str(d),
        "--from-verdict",
        str(out),
        "--knowledge-arm",
        S2,
        "--check",
        str(out),
    ]
    assert main(check) == 0


# ---------------------------------------------------------------------------
# gpumod-t7x0: --from-verdict refuses a non-pre-registered ctx_floor and restores
# knowledge arms
# ---------------------------------------------------------------------------


def test_cli_from_verdict_refuses_non_preregistered_ctx_floor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main([*_write_args(d, probes, out), "--ctx-floor", "65536"]) == 0
    capsys.readouterr()

    args = ["--results-dir", str(d), "--probes", str(probes)]
    assert main([*args, "--from-verdict", str(out), "--check", str(out)]) == 1
    err = capsys.readouterr().err
    assert "ctx_floor" in err
    assert "is not the pre-registered" in err


def test_cli_from_verdict_accepts_explicit_ctx_floor(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main([*_write_args(d, probes, out), "--ctx-floor", "65536"]) == 0

    args = ["--results-dir", str(d), "--probes", str(probes), "--ctx-floor", "65536"]
    assert main([*args, "--from-verdict", str(out), "--check", str(out)]) == 0


def test_cli_from_verdict_restores_knowledge_arms(tmp_path: Path) -> None:
    d, probes = _bench(tmp_path)
    out = tmp_path / "verdict.json"
    assert main([*_write_args(d, probes, out), "--knowledge-arm", Q]) == 0
    assert v.KNOWLEDGE_REASON in json.loads(out.read_text())["arms"][Q]["reasons"]

    args = ["--results-dir", str(d), "--probes", str(probes)]
    assert main([*args, "--from-verdict", str(out), "--check", str(out)]) == 0
