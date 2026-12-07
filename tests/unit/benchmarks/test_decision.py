"""Tests for the quality-first-v1 decision rule (gpumod-n40t.2).

Protocols come from ``protocol_factory``; arm data is built directly for the
rule tests and through ``load_arm_data`` for the loader/CLI tests.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from gpumod.benchmarks.agentworld.dataset import DOMAINS
from gpumod.benchmarks.decision import (
    RULE,
    ArmData,
    DecisionFile,
    ProbeFacts,
    decide_final,
    load_probe_facts,
    main,
    plan,
    safety_reasons,
)
from gpumod.benchmarks.protocol import (
    DecisionSpec,
    StressProbePolicy,
    VramFloorPolicy,
    protocol_hash,
)
from gpumod.benchmarks.verdict import _Needle
from tests.unit.benchmarks.protocol_factory import make_protocol, write_protocol

if TYPE_CHECKING:
    from pathlib import Path

INC = "qwen36-27b"
CH = "qwen4-35b-a3b-strata-bal"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _aw_keys() -> list[tuple[str, str, int]]:
    return [(DOMAINS[i % len(DOMAINS)], f"s{i}", 0) for i in range(14)]


def _aw_scores(
    base: float = 60.0, diffs: list[float] | None = None
) -> dict[tuple[str, str, int], float]:
    return {k: base + (diffs[i] if diffs else 0.0) for i, k in enumerate(_aw_keys())}


# The screen's measured AW shape (gpumod-n40t.2): 14 shared keys, paired diff
# mean about -10.36, sd about 34.6 -> a 95% lower bound around -30 that
# STRADDLES the -10 margin.
_SCREEN_DIFFS = [25.6 if i % 2 == 0 else -46.3 for i in range(14)]


def _arm_data(
    arm_id: str,
    *,
    passed: int | None = None,
    n_levels: int = 75,
    coding_mean: float = 100.0,
    tc: float = 6.0,
    ta: float = 30.0,
    aw: dict[tuple[str, str, int], float] | None = None,
    facts: ProbeFacts | None = None,
    n_truncated: int = 0,
) -> ArmData:
    levels = [True] * n_levels if passed is None else [i < passed for i in range(n_levels)]
    return ArmData(
        id=arm_id,
        levels=levels,
        coding_mean=coding_mean,
        tc=tc,
        ta=ta,
        aw=_aw_scores() if aw is None else aw,
        n_truncated=n_truncated,
        facts=facts,
    )


def _facts(arm_id: str, **overrides: Any) -> ProbeFacts:
    fields: dict[str, Any] = {
        "arm_id": arm_id,
        "label": "max-ctx",
        "engine": "llamacpp",
        "adopted": True,
        "status": "ok",
        "ctx": 212992,
        "needles": [_Needle(depth=d, found=True) for d in (0.1, 0.5, 0.9)],
        "vram_free_mb": 1154,
        "memavail_min_mb": 30000,
    }
    fields.update(overrides)
    return ProbeFacts.model_validate(fields)


def _arms(**ch_kwargs: Any) -> dict[str, ArmData]:
    ch_kwargs.setdefault("facts", _facts(CH))
    return {
        INC: _arm_data(INC, facts=_facts(INC)),
        CH: _arm_data(CH, **ch_kwargs),
    }


def _protocol(**overrides: Any) -> Any:
    return make_protocol(**overrides)


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


def test_rule_id_is_quality_first_v1() -> None:
    assert RULE == "quality-first-v1"


def test_adopt_requires_both_endpoints_noninferior() -> None:
    p = _protocol()
    d = decide_final(p, _arms())
    assert d.verdict == "ADOPT"
    assert d.winner == CH
    # Break the AW endpoint: the challenger drops ~10 points with the screen's
    # spread -> the paired lower bound is far below the margin.
    d2 = decide_final(p, _arms(aw=_aw_scores(diffs=_SCREEN_DIFFS)))
    assert d2.verdict == "KEEP"
    assert d2.winner is None


def test_coding_one_failure_vs_perfect_incumbent_not_noninferior_at_0_05() -> None:
    d = decide_final(_protocol(), _arms(passed=74))
    ch = d.arms[CH]
    assert ch.coding.p_ni is not None
    assert ch.coding.p_ni >= 0.025
    assert ch.coding.diff_ci is not None
    assert ch.coding.diff_ci[0] == pytest.approx(-0.0717, abs=1e-4)
    assert d.verdict == "KEEP"
    assert any("straddles the margin" in r for r in ch.reasons)


def test_aw_noninferior_uses_paired_lower_bound() -> None:
    # A negative mean diff with zero spread is still NI (lower bound -8 > -10).
    diffs = [-8.0] * 14
    d = decide_final(_protocol(), _arms(aw=_aw_scores(diffs=diffs)))
    assert d.verdict == "ADOPT"
    # A positive mean diff with huge spread is NOT NI: the lower bound sinks
    # below the margin even though the mean favors the challenger.
    spread = [40.0 if i % 2 == 0 else -40.0 for i in range(14)]
    d2 = decide_final(_protocol(), _arms(aw=_aw_scores(base=70.0, diffs=spread)))
    assert d2.verdict == "KEEP"
    assert any("straddles" in r for r in d2.arms[CH].reasons)


def test_holm_across_challengers_changes_outcome() -> None:
    # Two challengers, each 75/75 vs a perfect incumbent at margin 0.05: each
    # raw p is in (0.0125, 0.025) (the -0.0487 lower bound clears -0.05 only
    # just), so the unadjusted test passes but Holm's first step (alpha/2)
    # rejects neither -> KEEP. One challenger alone adopts.
    inc = _arm_data(INC, facts=_facts(INC))
    ch1 = _arm_data("qwen36-35b-a3b", facts=_facts("qwen36-35b-a3b"))
    ch2 = _arm_data("gemma4-31b-qat-q4", facts=_facts("gemma4-31b-qat-q4"))
    p = _protocol(
        arms=(
            make_protocol().arms[0].model_copy(update={"id": INC}),
            make_protocol().arms[1].model_copy(update={"id": "qwen36-35b-a3b"}),
        )
    )
    p2 = _protocol(
        arms=(
            make_protocol().arms[0],
            make_protocol().arms[1].model_copy(update={"id": "qwen36-35b-a3b"}),
            make_protocol().arms[0].model_copy(update={"id": "gemma4-31b-qat-q4"}),
        )
    )
    single = decide_final(p, {INC: inc, "qwen36-35b-a3b": ch1})
    assert single.verdict == "ADOPT"
    double = decide_final(p2, {INC: inc, "qwen36-35b-a3b": ch1, "gemma4-31b-qat-q4": ch2})
    assert double.verdict == "KEEP"
    assert double.holm.family_size == 2
    for arm_id in ("qwen36-35b-a3b", "gemma4-31b-qat-q4"):
        raw = double.arms[arm_id].coding.p_ni
        adj = double.arms[arm_id].coding.p_ni_holm
        assert raw is not None
        assert adj is not None
        assert raw < 0.025 <= adj


def test_speed_cap_blocks_slow_challenger() -> None:
    d = decide_final(_protocol(), _arms(tc=15.0))  # 2.5x the incumbent's Tc
    ch = d.arms[CH]
    assert ch.tc_ratio == 2.5
    assert d.verdict == "KEEP"
    assert any("tc_ratio" in r for r in ch.reasons)


def test_speed_not_a_win_criterion() -> None:
    # Slower than the incumbent but inside the cap -> still adopts.
    d = decide_final(_protocol(), _arms(tc=9.0, ta=45.0))
    assert d.verdict == "ADOPT"
    assert d.winner == CH


def test_ranking_coding_mean_then_aw_diff_then_tc() -> None:
    from gpumod.benchmarks.protocol import ArmProtocol

    extra_arms = (
        ArmProtocol(id="qwen36-35b-a3b", engine="llamacpp", sampler="thinking_coding"),
        ArmProtocol(id="gemma4-31b-qat-q4", engine="llamacpp", sampler="gemma_coding"),
    )
    p = _protocol(
        arms=(make_protocol().arms[0], *extra_arms),
        decision=DecisionSpec(rule=RULE, coding_ni_margin=0.10),
    )
    a = _arm_data("qwen36-35b-a3b", coding_mean=99.5, tc=6.0, facts=_facts("qwen36-35b-a3b"))
    b = _arm_data("gemma4-31b-qat-q4", coding_mean=99.0, tc=5.0, facts=_facts("gemma4-31b-qat-q4"))
    inc = _arm_data(INC, coding_mean=99.2, facts=_facts(INC))
    d = decide_final(
        p,
        {
            INC: inc,
            "qwen36-35b-a3b": a,
            "gemma4-31b-qat-q4": b,
        },
    )
    assert d.verdict == "ADOPT"
    assert d.winner == "qwen36-35b-a3b"  # higher coding mean
    # Same coding mean -> the better AW paired diff wins.
    a2 = _arm_data("qwen36-35b-a3b", coding_mean=99.2, tc=6.0, facts=_facts("qwen36-35b-a3b"))
    b2 = _arm_data(
        "gemma4-31b-qat-q4", coding_mean=99.2, tc=5.0, facts=_facts("gemma4-31b-qat-q4")
    )
    b2_aw = _aw_scores(diffs=[5.0] * 14)
    b2 = _arm_data(
        "gemma4-31b-qat-q4", coding_mean=99.2, tc=5.0, aw=b2_aw, facts=_facts("gemma4-31b-qat-q4")
    )
    d2 = decide_final(p, {INC: inc, "qwen36-35b-a3b": a2, "gemma4-31b-qat-q4": b2})
    assert d2.winner == "gemma4-31b-qat-q4"  # +5 AW diff beats 0
    # Equal coding mean and AW diff -> the faster Tc wins.
    a3 = _arm_data("qwen36-35b-a3b", coding_mean=99.2, tc=6.0, facts=_facts("qwen36-35b-a3b"))
    b3 = _arm_data(
        "gemma4-31b-qat-q4", coding_mean=99.2, tc=4.0, facts=_facts("gemma4-31b-qat-q4")
    )
    d3 = decide_final(p, {INC: inc, "qwen36-35b-a3b": a3, "gemma4-31b-qat-q4": b3})
    assert d3.winner == "gemma4-31b-qat-q4"


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------


def test_vram_floor_default_for_strata_arm() -> None:
    p = _protocol()
    strata_arm = p.arms[1]
    assert strata_arm.id == CH
    assert strata_arm.safety == VramFloorPolicy(policy="vram_floor", min_free_mib=1000)
    # Just at the floor -> no safety reasons; one MiB below -> blocked.
    ok = decide_final(p, _arms(facts=_facts(CH, vram_free_mb=1000)))
    assert ok.verdict == "ADOPT"
    blocked = decide_final(p, _arms(facts=_facts(CH, vram_free_mb=999)))
    assert blocked.verdict == "KEEP"
    assert any("vram_free_mb" in r for r in blocked.arms[CH].safety_reasons)


def test_stress_probe_policy_option_reads_host_events(tmp_path: Path) -> None:
    probes = tmp_path / "probes.jsonl"
    probes.write_text(
        json.dumps(
            {
                "arm_id": CH,
                "label": "max-ctx",
                "engine": "strata",
                "adopted": True,
                "status": "ok",
                "ctx": 212992,
                "needles": [{"depth": d, "found": True} for d in (0.1, 0.5, 0.9)],
                "memavail_min_mb": 8000,
            }
        )
        + "\n"
    )
    events = tmp_path / "host_events.jsonl"
    events.write_text(
        json.dumps(
            {
                "arm_id": CH,
                "label": "max-ctx",
                "xid_events": 0,
                "oom_events": 0,
                "hung_task_events": 0,
                "pinned_host_mib": 512,
            }
        )
        + "\n"
    )
    facts = load_probe_facts(probes, events)
    policy = StressProbePolicy(
        policy="stress_probe", max_pinned_host_mib=1024, min_memavail_mib=4000
    )
    assert safety_reasons(policy, facts[CH], ctx_floor=131072) == []


def test_stress_probe_unmeasured_fields_fail_with_reason() -> None:
    policy = StressProbePolicy(
        policy="stress_probe", max_pinned_host_mib=1024, min_memavail_mib=4000
    )
    row = _facts(
        CH,
        xid_events=None,
        oom_events=None,
        hung_task_events=None,
        pinned_host_mib=None,
        memavail_min_mb=None,
    )
    reasons = safety_reasons(policy, row, ctx_floor=131072)
    assert len(reasons) == 5
    assert all("not measured" in r for r in reasons)
    # Measured but dirty: an Xid error and a pinned-host breach are named.
    dirty = _facts(
        CH,
        xid_events=2,
        oom_events=0,
        hung_task_events=0,
        pinned_host_mib=2048,
        memavail_min_mb=8000,
    )
    reasons = safety_reasons(policy, dirty, ctx_floor=131072)
    assert any("xid_events 2 != 0" in r for r in reasons)
    assert any("pinned_host_mib 2048 > max 1024" in r for r in reasons)


def test_host_events_join_by_arm_and_label(tmp_path: Path) -> None:
    probes = tmp_path / "probes.jsonl"
    probes.write_text(json.dumps({"arm_id": CH, "label": "probe1", "adopted": True}) + "\n")
    events = tmp_path / "host_events.jsonl"
    events.write_text(
        json.dumps({"arm_id": CH, "label": "other", "xid_events": 7})
        + "\n"
        + json.dumps({"arm_id": CH, "label": "probe1", "xid_events": 0})
        + "\n"
    )
    facts = load_probe_facts(probes, events)
    assert facts[CH].xid_events == 0  # joined by (arm_id, label); "other" ignored


# ---------------------------------------------------------------------------
# Screen-shaped data
# ---------------------------------------------------------------------------


def test_screen_s1_data_is_keep_not_shown() -> None:
    # The 14 screen pi/S1 scores: paired diff mean ~ -10.36, sd ~ 34.6 -> the
    # 95% lower bound (~ -30) straddles -10 -> AW NI not shown -> KEEP.
    d = decide_final(_protocol(), _arms(aw=_aw_scores(diffs=_SCREEN_DIFFS)))
    ch = d.arms[CH]
    assert ch.aw.diff_ci is not None
    assert ch.aw.diff_ci[0] < -10.0 < ch.aw.diff_ci[1]
    assert d.verdict == "KEEP"
    assert d.winner is None
    assert any("straddles" in r for r in ch.reasons)


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------


def test_plan_flags_underpowered_n14() -> None:
    p = _protocol(aw_sample_per_domain=2)  # 2 x 7 domains = 14 samples
    report = plan(p)
    assert report.aw_configured == 14
    assert report.aw_n_k1 == 94
    assert report.underpowered is True


def test_plan_reports_coding_n_and_holm_n() -> None:
    p = _protocol(coding_iterations=15)
    report = plan(p, k_challengers=2)
    assert report.alpha_one_sided == 0.025
    assert report.holm_first_step == pytest.approx(0.0125)
    assert report.aw_n_k1 == 94
    assert report.aw_n_holm == 114
    assert report.coding_n_k1 == 183
    assert report.coding_n_holm == 222
    assert report.coding_configured == 75
    # With the factory default two arms (k=1) the protocol is coding-powered
    # only beyond 183 trials: 75 < 183 -> underpowered either way.
    assert plan(_protocol(coding_iterations=15)).underpowered is True


def test_plan_allow_underpowered_reason_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_protocol(
        tmp_path / "p.yaml",
        aw_sample_per_domain=2,
        decision=DecisionSpec(rule=RULE, allow_underpowered="operator knows the spread"),
    )
    monkeypatch.chdir(tmp_path)
    assert main(["plan", "--protocol", "p.yaml"]) == 0
    # Without the reason the same protocol exits 1.
    write_protocol(tmp_path / "q.yaml", aw_sample_per_domain=2)
    assert main(["plan", "--protocol", "q.yaml"]) == 1


# ---------------------------------------------------------------------------
# CLI: final
# ---------------------------------------------------------------------------


def _write_results(
    results_dir: Path,
    arm_id: str,
    *,
    passed: int = 75,
    n_levels: int = 75,
    aw_diffs: list[float] | None = None,
    stamp: str | None = None,
) -> None:
    levels = [
        {"level": i + 1, "duration_seconds": 6.0, "validation": {"passed": i < passed}}
        for i in range(n_levels)
    ]
    coding: dict[str, Any] = {
        "iterations": [{"levels": levels}],
        "summary": {"stats": {"mean": 100.0 if passed == n_levels else 99.0}},
    }
    if stamp is not None:
        coding["protocol"] = {"hash": stamp}
    (results_dir / f"result_{arm_id}.json").write_text(json.dumps(coding))
    records = [
        {
            "task": t,
            "id": i,
            "turn_idx": 0,
            "score_0_100": 60.0 + (aw_diffs[j] if aw_diffs else 0.0),
            "gen_seconds": 30.0,
            "finish_reason": "stop",
        }
        for j, (t, i, _) in enumerate(_aw_keys())
    ]
    aw: dict[str, Any] = {
        "records": records,
        "summary": {"overall": {"mean": 60.0, "n": len(records)}},
    }
    if stamp is not None:
        aw["protocol"] = {"hash": stamp}
    (results_dir / f"result_agentworld_{arm_id}.json").write_text(json.dumps(aw))


def _probes(tmp_path: Path) -> Path:
    probes = tmp_path / "probes.jsonl"
    rows = [
        {
            "arm_id": arm_id,
            "label": "max-ctx",
            "engine": "llamacpp",
            "adopted": True,
            "status": "ok",
            "ctx": 212992,
            "needles": [{"depth": d, "found": True} for d in (0.1, 0.5, 0.9)],
            "vram_free_mb": 1154,
        }
        for arm_id in (INC, CH)
    ]
    probes.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return probes


def _final_argv(
    tmp_path: Path, protocol: Path, *extra: str, results: str = "results"
) -> list[str]:
    return [
        "final",
        "--protocol",
        str(protocol),
        "--results-dir",
        str(tmp_path / results),
        "--probes",
        str(_probes(tmp_path)),
        *extra,
    ]


def test_refuses_result_with_other_protocol_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_protocol(tmp_path / "protocol.yaml")
    results = tmp_path / "results"
    results.mkdir()
    _write_results(results, INC, stamp="sha256:" + "a" * 64)
    _write_results(results, CH, stamp="sha256:" + "b" * 64)
    argv = [
        "final",
        "--protocol",
        "protocol.yaml",
        "--results-dir",
        str(results),
        "--probes",
        str(_probes(tmp_path)),
        "--write",
        "decision.json",
    ]
    assert main(argv) == 2


def test_decision_json_keys_pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    write_protocol(tmp_path / "protocol.yaml")
    results = tmp_path / "results"
    results.mkdir()
    stamp = protocol_hash(make_protocol())
    _write_results(results, INC, stamp=stamp)
    _write_results(results, CH, stamp=stamp)
    argv = [
        "final",
        "--protocol",
        "protocol.yaml",
        "--results-dir",
        "results",
        "--probes",
        "probes.jsonl",
        "--write",
        "decision.json",
    ]
    _probes(tmp_path)
    assert main(argv) == 0
    data = json.loads((tmp_path / "decision.json").read_text())
    assert set(data) == {
        "rule",
        "protocol_hash",
        "incumbent",
        "verdict",
        "winner",
        "holm",
        "arms",
    }
    assert data["rule"] == RULE
    assert data["protocol_hash"] == stamp
    assert set(data["holm"]) == {"family_size", "coding_p_adj", "aw_p_adj"}
    for arm in data["arms"].values():
        assert set(arm) == {
            "coding",
            "aw",
            "tc",
            "ta",
            "tc_ratio",
            "ta_ratio",
            "safety_reasons",
            "adoptable",
            "reasons",
        }
        assert set(arm["coding"]) == {
            "levels_passed",
            "levels_total",
            "pass_rate",
            "pass_rate_ci",
            "diff_ci",
            "p_ni",
            "p_ni_holm",
        }
        assert set(arm["aw"]) == {
            "n",
            "n_truncated",
            "mean",
            "mean_ci",
            "paired_n",
            "diff_mean",
            "diff_ci",
            "p_ni",
            "p_ni_holm",
        }
    assert data["arms"][INC]["aw"]["n_truncated"] == 0
    # The incumbent is not subject to safety or caps.
    assert data["arms"][INC]["safety_reasons"] == []
    assert data["arms"][INC]["tc_ratio"] == 1.0


def test_check_roundtrip_ok_and_mismatch_exit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_protocol(tmp_path / "protocol.yaml")
    results = tmp_path / "results"
    results.mkdir()
    stamp = protocol_hash(make_protocol())
    _write_results(results, INC, stamp=stamp)
    _write_results(results, CH, stamp=stamp)
    _probes(tmp_path)
    base = [
        "final",
        "--protocol",
        "protocol.yaml",
        "--results-dir",
        "results",
        "--probes",
        "probes.jsonl",
    ]
    assert main([*base, "--write", "decision.json"]) == 0
    assert main([*base, "--check", "decision.json"]) == 0
    tampered = json.loads((tmp_path / "decision.json").read_text())
    tampered["winner"] = "someone-else"
    (tmp_path / "decision.json").write_text(json.dumps(tampered))
    assert main([*base, "--check", "decision.json"]) == 1


def test_decision_json_paths_are_cwd_relative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_protocol(tmp_path / "protocol.yaml")
    results = tmp_path / "results"
    results.mkdir()
    _write_results(results, INC, stamp="sha256:" + "a" * 64)
    _write_results(results, CH, stamp="sha256:" + "b" * 64)
    _probes(tmp_path)
    argv = [
        "final",
        "--protocol",
        "protocol.yaml",
        "--results-dir",
        "results",
        "--probes",
        "probes.jsonl",
        "--allow-mixed-protocol",
        "operator ruled",
        "--write",
        "decision.json",
    ]
    assert main(argv) == 0
    data = json.loads((tmp_path / "decision.json").read_text())
    assert data["protocol_override"]["reason"] == "operator ruled"
    for key in data["protocol_override"]["hashes"]:
        assert not key.startswith("/")
        assert key.startswith("results/")
    # Sanity: a parsed DecisionFile round-trips through to_json.
    assert DecisionFile.model_validate(data).to_json() == data
