"""Tests for the Stage 2 -> 3 screen promotion (gpumod-bqt2.4, Part A).

Promotion-eligible = every present coding level passed (25/25 in the screen) AND E2
(the arm's adopted ``smoke/probes.jsonl`` row: ctx >= floor, >= 1000 MiB free, needles
found) AND AgentWorld mean >= the incumbent's minus the allowance (10). Eligible arms
are ranked by ``verdict.rank_key``; the top <= 2 are finalists; none -> futility.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from gpumod.benchmarks.screen_promotion import main, promote
from gpumod.benchmarks.verdict import ArmMetrics, load_arm, load_probes

PI = "qwen38-27b-pi-q4xl-mtp-nb"
T06 = "qwen4-35b-a3b-iq4xs-t06"
S1 = "qwen4-35b-a3b-iq4xs-low"
S3 = "qwen4-35b-a3b-iq4xs-e8"
S4 = "qwen4-35b-a3b-iq4nl-e8"

_ALL = [[True] * 5] * 5  # 5 iterations x 5 levels = 25
_ONE_MISS = [[True] * 5] * 4 + [[True] * 4 + [False]]

_TOP_KEYS = {
    "rule",
    "incumbent",
    "challengers",
    "ctx_floor",
    "aw_allowance",
    "aw_bar",
    "probes",
    "arms",
    "ranked",
    "finalists",
    "futility",
}
_ARM_KEYS = {
    "eligible",
    "rank",
    "levels_passed",
    "levels_total",
    "coding_mean",
    "aw_mean",
    "tc",
    "reasons",
}


# ---------------------------------------------------------------------------
# Fixture helpers (pattern copied from test_verdict.py; never import test modules)
# ---------------------------------------------------------------------------


def _coding(
    levels: list[list[bool]], *, mean: float = 99.0, duration: float = 2.0
) -> dict[str, Any]:
    iters = [
        {
            "iteration": i + 1,
            "levels": [
                {"level": j + 1, "duration_seconds": duration, "validation": {"passed": ok}}
                for j, ok in enumerate(it)
            ],
        }
        for i, it in enumerate(levels)
    ]
    lowest = 100 if all(map(all, levels)) else 80
    return {"iterations": iters, "summary": {"stats": {"mean": mean, "min": lowest}}}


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


def _adopted(arm_id: str, **kw: Any) -> dict[str, Any]:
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


def _write_probes(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


@pytest.fixture(autouse=True)
def _in_tmp_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # promotion.json stores paths relative to the cwd; run every test from tmp_path.
    monkeypatch.chdir(tmp_path)


def _load(
    arm_id: str,
    coding: dict[str, Any],
    aw: dict[str, Any],
    probe_rows: list[dict[str, Any]] | None = None,
) -> ArmMetrics:
    d = Path("screen")
    _write_arm(d, arm_id, coding, aw)
    rows = probe_rows if probe_rows is not None else [_adopted(arm_id)]
    probes = _write_probes(Path("smoke") / f"probes_{arm_id}.jsonl", rows)
    return load_arm(d, arm_id, load_probes(probes))


def _pi(aw_mean: float = 57.5) -> ArmMetrics:
    # The incumbent may fail a level and has no adopted row; it is not screened.
    return _load(PI, _coding(_ONE_MISS), _aw(aw_mean), probe_rows=[])


# ---------------------------------------------------------------------------
# promote(): eligibility
# ---------------------------------------------------------------------------


def test_all_levels_e2_and_aw_bar_is_eligible() -> None:
    out = promote(_pi(), [_load(T06, _coding(_ALL), _aw(60.0))])
    arm = out.arms[T06]
    assert arm.eligible is True
    assert arm.reasons == []
    assert arm.rank == 1
    assert (arm.levels_passed, arm.levels_total) == (25, 25)
    assert out.ranked == [T06]
    assert out.finalists == [T06]
    assert out.futility is False
    assert out.aw_bar == pytest.approx(47.5)


def test_aw_exactly_at_bar_is_eligible() -> None:
    # pi 57.5 -> bar 47.5; an arm at exactly 47.5 passes (>=).
    out = promote(_pi(57.5), [_load(T06, _coding(_ALL), _aw(47.5))])
    assert out.aw_bar == 47.5
    assert out.arms[T06].eligible is True
    assert out.finalists == [T06]


def test_aw_below_bar_not_eligible() -> None:
    out = promote(_pi(57.5), [_load(T06, _coding(_ALL), _aw(47.4))])
    arm = out.arms[T06]
    assert arm.eligible is False
    assert arm.rank is None
    assert any(r.startswith("AW:") and "47.5" in r for r in arm.reasons)
    assert out.finalists == []


def test_one_failed_level_not_eligible() -> None:
    out = promote(_pi(), [_load(T06, _coding(_ONE_MISS), _aw(70.0))])
    arm = out.arms[T06]
    assert arm.eligible is False
    assert (arm.levels_passed, arm.levels_total) == (24, 25)
    assert any(r.startswith("levels:") and "24/25" in r for r in arm.reasons)


def test_e2_failure_not_eligible_reason_names_e2() -> None:
    low_ctx = _load(S1, _coding(_ALL), _aw(70.0), [_adopted(S1, ctx=98304)])
    abandoned = _load(
        S3,
        _coding(_ALL),
        _aw(70.0),
        [{"arm_id": S3, "status": "abandoned", "reason": "below the 1000 MiB floor"}],
    )
    out = promote(_pi(), [low_ctx, abandoned])
    assert out.arms[S1].eligible is False
    assert any(r.startswith("E2:") and "98304" in r for r in out.arms[S1].reasons)
    assert out.arms[S3].eligible is False
    assert any(r.startswith("E2:") and "abandoned" in r for r in out.arms[S3].reasons)
    assert out.futility is True


# ---------------------------------------------------------------------------
# promote(): ranking, finalists, futility
# ---------------------------------------------------------------------------


def test_ranked_by_rank_key_top_two_finalists() -> None:
    # rank_key = (levels passed, coding mean, AW mean, -Tc), higher is better.
    chs = [
        _load(T06, _coding(_ALL, mean=99.0), _aw(60.0)),
        _load(S1, _coding(_ALL, mean=100.0), _aw(50.0)),
        _load(S3, _coding(_ALL, mean=100.0), _aw(55.0)),
        _load(S4, _coding(_ALL, mean=100.0, duration=1.0), _aw(55.0)),
    ]
    out = promote(_pi(), chs)
    assert out.ranked == [S4, S3, S1, T06]
    assert out.finalists == [S4, S3]
    assert [out.arms[a].rank for a in (S4, S3, S1, T06)] == [1, 2, 3, 4]
    assert out.futility is False


def test_futility_when_none_eligible() -> None:
    chs = [
        _load(T06, _coding(_ONE_MISS), _aw(60.0)),
        _load(S1, _coding(_ALL), _aw(10.0)),
    ]
    out = promote(_pi(), chs)
    assert out.ranked == []
    assert out.finalists == []
    assert out.futility is True


def test_incumbent_never_a_finalist() -> None:
    # Even a flawless incumbent with an adopted row is never promoted.
    pi = _load(PI, _coding(_ALL, mean=100.0), _aw(90.0))
    out = promote(pi, [_load(T06, _coding(_ALL), _aw(85.0))])
    assert PI not in out.ranked
    assert PI not in out.finalists
    assert out.arms[PI].eligible is False
    assert out.arms[PI].rank is None
    assert out.finalists == [T06]
    with pytest.raises(ValueError, match="incumbent"):
        promote(pi, [pi])


# ---------------------------------------------------------------------------
# CLI: --write / --check, pinned promotion.json
# ---------------------------------------------------------------------------


def _bench() -> tuple[Path, Path]:
    # pi drops one level (AW 57.5 -> bar 47.5); T06 + S1 eligible; S3 below the AW bar.
    d = Path("bench") / "screen"
    _write_arm(d, PI, _coding(_ONE_MISS), _aw(57.5))
    _write_arm(d, T06, _coding(_ALL, mean=100.0), _aw(60.0))
    _write_arm(d, S1, _coding(_ALL), _aw(50.0))
    _write_arm(d, S3, _coding(_ALL), _aw(40.0))
    probes = _write_probes(
        Path("bench") / "smoke" / "probes.jsonl", [_adopted(T06), _adopted(S1), _adopted(S3)]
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
        T06,
        "--challenger",
        S1,
        "--challenger",
        S3,
        "--write",
        str(out),
    ]


def test_cli_write_then_check_roundtrip() -> None:
    d, probes = _bench()
    out = d / "promotion.json"
    assert main(_write_args(d, probes, out)) == 0

    data = json.loads(out.read_text())
    assert set(data) == _TOP_KEYS
    assert data["rule"] == "screen:25/25+E2+AW>=pi-10"
    assert data["incumbent"] == PI
    assert data["challengers"] == [T06, S1, S3]
    assert data["ctx_floor"] == 131072
    assert data["aw_allowance"] == 10.0
    assert data["aw_bar"] == 47.5
    for arm in data["arms"].values():
        assert set(arm) == _ARM_KEYS
    assert data["ranked"] == [T06, S1]
    assert data["finalists"] == [T06, S1]
    assert data["futility"] is False
    assert data["arms"][S3]["eligible"] is False

    # --check alone reads the ids, probes, ctx_floor and allowance from the file.
    assert main(["--results-dir", str(d), "--check", str(out)]) == 0


def test_cli_check_mismatch_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    d, probes = _bench()
    out = d / "promotion.json"
    assert main(_write_args(d, probes, out)) == 0
    data = json.loads(out.read_text())
    data["finalists"] = [S1]
    out.write_text(json.dumps(data))

    assert main(["--results-dir", str(d), "--check", str(out)]) == 1
    assert "finalists" in capsys.readouterr().err


def test_cli_missing_result_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    d, probes = _bench()
    args = _write_args(d, probes, d / "promotion.json")
    args[args.index(S3)] = "no-such-arm"
    assert main(args) == 2
    assert "no-such-arm" in capsys.readouterr().err
    # A missing --check file is missing input too.
    assert main(["--results-dir", str(d), "--check", str(d / "absent.json")]) == 2


def test_paths_stored_relative(tmp_path: Path) -> None:
    d, probes = _bench()
    out = d / "promotion.json"
    assert main(_write_args(d, probes.resolve(), out)) == 0
    data = json.loads(out.read_text())
    assert data["probes"] == "bench/smoke/probes.jsonl"
    assert str(tmp_path) not in out.read_text()


# ---------------------------------------------------------------------------
# gpumod-t7x0: --check refuses a non-pre-registered allowance / floor; the rule
# string follows the allowance
# ---------------------------------------------------------------------------


def test_cli_check_refuses_non_preregistered_aw_allowance(
    capsys: pytest.CaptureFixture[str],
) -> None:
    d, probes = _bench()
    out = d / "promotion.json"
    assert main([*_write_args(d, probes, out), "--aw-allowance", "20"]) == 0
    capsys.readouterr()

    assert main(["--results-dir", str(d), "--check", str(out)]) == 1
    err = capsys.readouterr().err
    assert "aw_allowance" in err
    assert "is not the pre-registered" in err


def test_cli_check_refuses_non_preregistered_ctx_floor(
    capsys: pytest.CaptureFixture[str],
) -> None:
    d, probes = _bench()
    out = d / "promotion.json"
    assert main([*_write_args(d, probes, out), "--ctx-floor", "65536"]) == 0
    capsys.readouterr()

    assert main(["--results-dir", str(d), "--check", str(out)]) == 1
    err = capsys.readouterr().err
    assert "ctx_floor" in err
    assert "is not the pre-registered" in err


def test_cli_check_accepts_deliberate_deviation_with_flag() -> None:
    d, probes = _bench()
    out = d / "promotion.json"
    assert main([*_write_args(d, probes, out), "--aw-allowance", "20"]) == 0
    assert json.loads(out.read_text())["rule"] == "screen:25/25+E2+AW>=pi-20"

    assert main(["--results-dir", str(d), "--check", str(out), "--aw-allowance", "20"]) == 0


def test_rule_string_follows_aw_allowance() -> None:
    pi = _pi()
    t06 = _load(T06, _coding(_ALL), _aw(60.0))
    probes = "smoke/probes.jsonl"
    assert promote(pi, [t06], aw_allowance=20).to_file(probes).rule == "screen:25/25+E2+AW>=pi-20"
    assert promote(pi, [t06]).to_file(probes).rule == "screen:25/25+E2+AW>=pi-10"
