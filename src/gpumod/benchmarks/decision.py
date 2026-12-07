"""Decision rule ``quality-first-v1`` (gpumod-n40t.2) — CI-based non-inferiority.

Replaces point-estimate gating with two NI tests, both challenger-minus-incumbent:

1. **Coding** — Newcombe hybrid-score CI on pass counts (unpaired):
   ``newcombe_ni_p(s_inc, n_inc, s_ch, n_ch, margin)``.
2. **AgentWorld** — paired t test over shared ``(task, id, turn_idx)`` keys
   (missing keys are reported, never imputed).

Each endpoint is Holm-adjusted across challengers (family = the challengers;
intersection-union across endpoints, so no correction between them). E2 safety
comes from the adopted probe row (plus host events under ``stress_probe``), and
speed is capped, never rewarded. A challenger is **adoptable** iff all hold;
the winner is ranked by coding mean, then AW paired diff, then ``-Tc``.

The bqt2 rules (:mod:`gpumod.benchmarks.verdict`,
:mod:`gpumod.benchmarks.screen_promotion`) are untouched. Disclosed as a
post-screen change; see docs/benchmarks/README.md.

CLI::

    python -m gpumod.benchmarks.decision plan --protocol P
    python -m gpumod.benchmarks.decision final --protocol P --results-dir D \
        --probes F [--host-events H] [--allow-mixed-protocol R] (--write OUT | --check OUT)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean as _mean
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict

from gpumod.benchmarks.agentworld.dataset import DOMAINS as _ALL_DOMAINS
from gpumod.benchmarks.protocol import (
    ArmProtocol,
    BenchProtocol,
    DecisionSpec,
    SafetyPolicy,
    StressProbePolicy,
    VramFloorPolicy,
    check_uniform,
    protocol_hash,
    result_stamp,
)
from gpumod.benchmarks.protocol import (
    arm as protocol_arm,
)
from gpumod.benchmarks.stats import (
    PairedDiff,
    holm,
    mean_ci,
    n_binomial_ni,
    n_paired_ni,
    newcombe_diff_ci,
    newcombe_ni_p,
    paired_ci,
    paired_diff,
    paired_ni_p,
    wilson_ci,
)
from gpumod.benchmarks.verdict import NEEDLE_DEPTHS, _Needle, cwd_relative, json_diff

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

RULE = "quality-first-v1"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Loose(BaseModel):
    model_config = ConfigDict(extra="ignore")


# ---------------------------------------------------------------------------
# Probe facts (probes.jsonl adopted row + optional host-event join)
# ---------------------------------------------------------------------------


class ProbeFacts(_Loose):
    """The fields a safety check may read: a probes.jsonl row, with the
    arm's host-event row (R4's field names, joined by ``(arm_id, label)``)
    merged into the None fields."""

    arm_id: str | None = None
    label: str | None = None
    engine: str | None = None
    adopted: bool | None = None
    status: str | None = None
    ctx: int | None = None
    needles: list[_Needle] | None = None
    vram_free_mb: int | None = None
    memavail_min_mb: int | None = None
    xid_events: int | None = None
    oom_events: int | None = None
    hung_task_events: int | None = None
    pinned_host_mib: int | None = None


def load_probe_facts(probes: Path, host_events: Path | None = None) -> dict[str, ProbeFacts]:
    """The adopted probes.jsonl row per arm (more than one is an error).

    ``host_events.jsonl`` rows are read with a local loose model (R4's field
    names) and merged into the adopted row sharing ``(arm_id, label)``.
    """
    facts: dict[str, ProbeFacts] = {}
    for line in probes.read_text().splitlines():
        if not line.strip():
            continue
        row = ProbeFacts.model_validate_json(line)
        if row.arm_id is None or row.adopted is not True:
            continue
        if row.arm_id in facts:
            raise ValueError(f"{row.arm_id}: more than one adopted probe row")
        facts[row.arm_id] = row
    if host_events is not None:
        for line in host_events.read_text().splitlines():
            if not line.strip():
                continue
            ev = ProbeFacts.model_validate_json(line)
            base = facts.get(ev.arm_id or "")
            if base is None or (ev.label is not None and ev.label != base.label):
                continue
            merged = base.model_dump()
            merged.update({k: v for k, v in ev.model_dump().items() if v is not None})
            facts[base.arm_id or ""] = ProbeFacts.model_validate(merged)
    return facts


def _common_reasons(row: ProbeFacts, *, ctx_floor: int) -> list[str]:
    """Adopted, status "ok", ctx floor, needles at 0.1/0.5/0.9."""
    reasons: list[str] = []
    if row.adopted is not True:
        reasons.append("probe row is not adopted")
    if row.status != "ok":
        reasons.append(f"probe row status {row.status!r}, not 'ok'")
    if row.ctx is None or row.ctx < ctx_floor:
        reasons.append(f"ctx {row.ctx} < floor {ctx_floor}")
    found = {n.depth for n in (row.needles or []) if n.found}
    missing = sorted(NEEDLE_DEPTHS - found)
    if missing:
        reasons.append(f"needles not found at {missing}")
    return reasons


def _vram_floor_reasons(policy: VramFloorPolicy, row: ProbeFacts) -> list[str]:
    if row.vram_free_mb is None:
        return ["vram_free_mb not measured"]
    if row.vram_free_mb < policy.min_free_mib:
        return [f"vram_free_mb {row.vram_free_mb} < min_free_mib {policy.min_free_mib}"]
    return []


def _stress_probe_reasons(policy: StressProbePolicy, row: ProbeFacts) -> list[str]:
    reasons: list[str] = []
    for field in ("xid_events", "oom_events", "hung_task_events"):
        value = getattr(row, field)
        if value is None:
            reasons.append(f"{field} not measured")
        elif value != 0:
            reasons.append(f"{field} {value} != 0")
    if row.pinned_host_mib is None:
        reasons.append("pinned_host_mib not measured")
    elif row.pinned_host_mib > policy.max_pinned_host_mib:
        reasons.append(f"pinned_host_mib {row.pinned_host_mib} > max {policy.max_pinned_host_mib}")
    if row.memavail_min_mb is None:
        reasons.append("memavail_min_mb not measured")
    elif row.memavail_min_mb < policy.min_memavail_mib:
        reasons.append(f"memavail_min_mb {row.memavail_min_mb} < min {policy.min_memavail_mib}")
    return reasons


def safety_reasons(policy: SafetyPolicy, row: ProbeFacts | None, *, ctx_floor: int) -> list[str]:
    """Every unsatisfied condition of ``policy`` against the arm's probe row.

    Common: adopted, status "ok", ctx >= floor, needles found at 0.1/0.5/0.9.
    """
    if row is None:
        return ["no adopted probe row"]
    if isinstance(policy, VramFloorPolicy):
        return _common_reasons(row, ctx_floor=ctx_floor) + _vram_floor_reasons(policy, row)
    return _common_reasons(row, ctx_floor=ctx_floor) + _stress_probe_reasons(policy, row)


# ---------------------------------------------------------------------------
# Arm data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmData:
    """Everything quality-first-v1 reads about one arm."""

    id: str
    levels: list[bool]
    coding_mean: float
    tc: float
    ta: float
    aw: dict[tuple[str, str, int], float]
    n_truncated: int
    facts: ProbeFacts | None


def _require(data: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in data:
        raise ValueError(f"{where}: missing {key!r}")
    return data[key]


def load_arm_data(
    results_dir: Path, arm_id: str, facts: Mapping[str, ProbeFacts] | None = None
) -> ArmData:
    """Read ``result_<id>.json`` + ``result_agentworld_<id>.json`` per the
    pinned input mapping (epic "What C6b consumes", R2 row)."""
    where = f"result_{arm_id}.json"
    coding = json.loads((results_dir / where).read_text())
    levels: list[bool] = []
    durations: list[float] = []
    for it in _require(coding, "iterations", where):
        for lv in _require(it, "levels", where):
            levels.append(bool(_require(_require(lv, "validation", where), "passed", where)))
            durations.append(float(_require(lv, "duration_seconds", where)))
    coding_mean = float(
        _require(_require(_require(coding, "summary", where), "stats", where), "mean", where)
    )
    aw_where = f"result_agentworld_{arm_id}.json"
    aw = json.loads((results_dir / aw_where).read_text())
    aw_scores: dict[tuple[str, str, int], float] = {}
    gen_seconds: list[float] = []
    n_truncated = 0
    for r in _require(aw, "records", aw_where):
        key = (
            str(_require(r, "task", aw_where)),
            str(_require(r, "id", aw_where)),
            int(_require(r, "turn_idx", aw_where)),
        )
        aw_scores[key] = float(_require(r, "score_0_100", aw_where))
        gen_seconds.append(float(_require(r, "gen_seconds", aw_where)))
        if r.get("finish_reason") == "length":
            n_truncated += 1
    return ArmData(
        id=arm_id,
        levels=levels,
        coding_mean=coding_mean,
        tc=_mean(durations) if durations else 0.0,
        ta=_mean(gen_seconds) if gen_seconds else 0.0,
        aw=aw_scores,
        n_truncated=n_truncated,
        facts=None if facts is None else facts.get(arm_id),
    )


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanReport:
    """``plan`` output: configured n vs the NI-test n at k=1 and Holm step 1."""

    alpha_one_sided: float
    holm_first_step: float
    family_size: int
    aw_n_k1: int
    aw_n_holm: int
    aw_configured: int | None
    coding_n_k1: int
    coding_n_holm: int
    coding_configured: int | None
    underpowered: bool


def _decision(p: BenchProtocol) -> DecisionSpec:
    if p.decision is None:
        raise ValueError(f"protocol {p.name!r} (stage {p.stage}) has no decision spec")
    return p.decision


def plan(p: BenchProtocol, *, k_challengers: int | None = None) -> PlanReport:
    """Sample-size check for the protocol's decision spec (gpumod-n40t.2)."""
    dec = _decision(p)
    k = k_challengers if k_challengers is not None else max(1, len(p.arms) - 1)
    alpha_one_sided = dec.alpha / 2
    holm_first_step = alpha_one_sided / k
    aw_n_k1 = n_paired_ni(
        dec.aw_pilot_sd, dec.aw_ni_margin, alpha_one_sided=alpha_one_sided, power=dec.power
    )
    aw_n_holm = n_paired_ni(
        dec.aw_pilot_sd, dec.aw_ni_margin, alpha_one_sided=holm_first_step, power=dec.power
    )
    domains = p.agentworld.domains or _ALL_DOMAINS
    aw_configured: int | None = (
        p.agentworld.sample_per_domain * len(domains)
        if p.agentworld.sample_per_domain is not None
        else None  # full dataset
    )
    coding_n_k1 = (
        n_binomial_ni(
            dec.coding_pilot_pass_rate,
            dec.coding_ni_margin,
            alpha_one_sided=alpha_one_sided,
            power=dec.power,
        )
        if p.coding is not None
        else 0
    )
    coding_n_holm = (
        n_binomial_ni(
            dec.coding_pilot_pass_rate,
            dec.coding_ni_margin,
            alpha_one_sided=holm_first_step,
            power=dec.power,
        )
        if p.coding is not None
        else 0
    )
    coding_configured = (
        p.coding.iterations * len(p.coding.levels) if p.coding is not None else None
    )
    underpowered = bool(
        (aw_configured is not None and aw_configured < aw_n_holm)
        or (coding_configured is not None and coding_configured < coding_n_holm)
    )
    return PlanReport(
        alpha_one_sided=alpha_one_sided,
        holm_first_step=holm_first_step,
        family_size=k,
        aw_n_k1=aw_n_k1,
        aw_n_holm=aw_n_holm,
        aw_configured=aw_configured,
        coding_n_k1=coding_n_k1,
        coding_n_holm=coding_n_holm,
        coding_configured=coding_configured,
        underpowered=underpowered,
    )


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


class _CodingDecision(_Strict):
    levels_passed: int
    levels_total: int
    pass_rate: float
    pass_rate_ci: tuple[float, float] | None
    diff_ci: tuple[float, float] | None
    p_ni: float | None
    p_ni_holm: float | None


class _AWDecision(_Strict):
    n: int
    n_truncated: int
    mean: float
    mean_ci: tuple[float, float] | None
    paired_n: int
    diff_mean: float | None
    diff_ci: tuple[float, float] | None
    p_ni: float | None
    p_ni_holm: float | None


class _ArmDecision(_Strict):
    coding: _CodingDecision
    aw: _AWDecision
    tc: float
    ta: float
    tc_ratio: float | None
    ta_ratio: float | None
    safety_reasons: list[str]
    adoptable: bool
    reasons: list[str]


class _Holm(_Strict):
    family_size: int
    coding_p_adj: dict[str, float]
    aw_p_adj: dict[str, float]


class DecisionFile(_Strict):
    """Pinned decision.json schema (epic "What C6b consumes", R2 row).

    ``protocol_override`` is written only when mixed stamps were merged under a
    recorded reason; otherwise the key is absent.
    """

    rule: str
    protocol_hash: str
    incumbent: str
    verdict: Literal["ADOPT", "KEEP"]
    winner: str | None
    holm: _Holm
    arms: dict[str, _ArmDecision]
    protocol_override: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        if data["protocol_override"] is None:
            del data["protocol_override"]
        return data


@dataclass(frozen=True)
class _ChallengerOutcome:
    id: str
    coding_p_ni: float
    aw_p_ni: float
    coding_diff_ci: tuple[float, float]
    aw_diff: PairedDiff
    aw_diff_ci: tuple[float, float]
    tc_ratio: float | None
    ta_ratio: float | None
    safety: list[str]


def _outcomes(
    p: BenchProtocol, arms: Mapping[str, ArmData], inc: ArmData, dec: DecisionSpec
) -> dict[str, _ChallengerOutcome]:
    out: dict[str, _ChallengerOutcome] = {}
    for arm_id, ch in arms.items():
        if arm_id == inc.id:
            continue
        arm: ArmProtocol = protocol_arm(p, arm_id)
        s_inc, n_inc = sum(inc.levels), len(inc.levels)
        s_ch, n_ch = sum(ch.levels), len(ch.levels)
        if n_inc == 0 or n_ch == 0:
            raise ValueError(f"{arm_id}: no coding levels")
        coding_p = newcombe_ni_p(s_inc, n_inc, s_ch, n_ch, dec.coding_ni_margin)
        coding_diff_ci = newcombe_diff_ci(s_inc, n_inc, s_ch, n_ch, confidence=1.0 - dec.alpha)
        aw_diff = paired_diff(inc.aw, ch.aw)
        aw_diff_ci = paired_ci(aw_diff, confidence=1.0 - dec.alpha)
        out[arm_id] = _ChallengerOutcome(
            id=arm_id,
            coding_p_ni=coding_p,
            aw_p_ni=paired_ni_p(aw_diff, dec.aw_ni_margin),
            coding_diff_ci=coding_diff_ci,
            aw_diff=aw_diff,
            aw_diff_ci=aw_diff_ci,
            tc_ratio=ch.tc / inc.tc if inc.tc > 0 else None,
            ta_ratio=ch.ta / inc.ta if inc.ta > 0 else None,
            safety=safety_reasons(arm.safety, ch.facts, ctx_floor=dec.ctx_floor),
        )
    return out


def decide_final(p: BenchProtocol, arms: Mapping[str, ArmData]) -> DecisionFile:
    """Apply quality-first-v1; every threshold comes from ``p.decision``."""
    dec = _decision(p)
    inc_id = p.incumbent
    inc = arms[inc_id]
    outcomes = _outcomes(p, arms, inc, dec)
    alpha_one_sided = dec.alpha / 2

    if dec.multiplicity == "holm":
        coding_adj = holm({k: o.coding_p_ni for k, o in outcomes.items()})
        aw_adj = holm({k: o.aw_p_ni for k, o in outcomes.items()})
    else:
        coding_adj = {k: o.coding_p_ni for k, o in outcomes.items()}
        aw_adj = {k: o.aw_p_ni for k, o in outcomes.items()}

    arm_decisions: dict[str, _ArmDecision] = {}
    adoptable: list[_ChallengerOutcome] = []
    for arm_id, data in arms.items():
        if arm_id == inc_id:
            arm_decisions[arm_id] = _incumbent_decision(data)
            continue
        o = outcomes[arm_id]
        coding_ok = coding_adj[arm_id] < alpha_one_sided
        if o.aw_diff.n == 0:
            aw_ok = False
            reasons = ["no paired AW samples"]
        else:
            aw_ok = aw_adj[arm_id] < alpha_one_sided
            reasons = []
        caps_ok = (o.tc_ratio is None or o.tc_ratio <= dec.tc_cap) and (
            o.ta_ratio is None or o.ta_ratio <= dec.ta_cap
        )
        is_adoptable = coding_ok and aw_ok and not o.safety and caps_ok
        reasons += _endpoint_reasons(o, coding_ok, aw_ok, dec)
        reasons += [f"safety: {r}" for r in o.safety]
        if o.tc_ratio is not None and o.tc_ratio > dec.tc_cap:
            reasons.append(f"tc_ratio {o.tc_ratio:.3f} > cap {dec.tc_cap}")
        if o.ta_ratio is not None and o.ta_ratio > dec.ta_cap:
            reasons.append(f"ta_ratio {o.ta_ratio:.3f} > cap {dec.ta_cap}")
        if is_adoptable:
            adoptable.append(o)
        arm_decisions[arm_id] = _challenger_decision(
            data, o, coding_adj[arm_id], aw_adj[arm_id], is_adoptable, reasons
        )

    if adoptable:
        winner = max(
            adoptable,
            key=lambda o: (arms[o.id].coding_mean, o.aw_diff.mean, -arms[o.id].tc),
        ).id
        verdict_name: Literal["ADOPT", "KEEP"] = "ADOPT"
    else:
        winner = None
        verdict_name = "KEEP"

    return DecisionFile(
        rule=RULE,
        protocol_hash=protocol_hash(p),
        incumbent=inc_id,
        verdict=verdict_name,
        winner=winner,
        holm=_Holm(
            family_size=len(outcomes),
            coding_p_adj=coding_adj,
            aw_p_adj=aw_adj,
        ),
        arms=arm_decisions,
    )


def _incumbent_decision(data: ArmData) -> _ArmDecision:
    s, n = sum(data.levels), len(data.levels)
    aw_scores = list(data.aw.values())
    return _ArmDecision(
        coding=_CodingDecision(
            levels_passed=s,
            levels_total=n,
            pass_rate=s / n if n else 0.0,
            pass_rate_ci=wilson_ci(s, n) if n else None,
            diff_ci=None,
            p_ni=None,
            p_ni_holm=None,
        ),
        aw=_AWDecision(
            n=len(aw_scores),
            n_truncated=data.n_truncated,
            mean=_mean(aw_scores) if aw_scores else 0.0,
            mean_ci=mean_ci(aw_scores)[1:] if aw_scores else None,
            paired_n=len(aw_scores),
            diff_mean=None,
            diff_ci=None,
            p_ni=None,
            p_ni_holm=None,
        ),
        tc=data.tc,
        ta=data.ta,
        tc_ratio=1.0,
        ta_ratio=1.0,
        safety_reasons=[],
        adoptable=False,
        reasons=["incumbent (not a challenger)"],
    )


def _challenger_decision(
    data: ArmData,
    o: _ChallengerOutcome,
    coding_p_holm: float,
    aw_p_holm: float,
    adoptable: bool,
    reasons: list[str],
) -> _ArmDecision:
    s, n = sum(data.levels), len(data.levels)
    aw_scores = list(data.aw.values())
    return _ArmDecision(
        coding=_CodingDecision(
            levels_passed=s,
            levels_total=n,
            pass_rate=s / n if n else 0.0,
            pass_rate_ci=wilson_ci(s, n) if n else None,
            diff_ci=o.coding_diff_ci,
            p_ni=o.coding_p_ni,
            p_ni_holm=coding_p_holm,
        ),
        aw=_AWDecision(
            n=len(aw_scores),
            n_truncated=data.n_truncated,
            mean=_mean(aw_scores) if aw_scores else 0.0,
            mean_ci=mean_ci(aw_scores)[1:] if aw_scores else None,
            paired_n=o.aw_diff.n,
            diff_mean=o.aw_diff.mean,
            diff_ci=o.aw_diff_ci,
            p_ni=o.aw_p_ni,
            p_ni_holm=aw_p_holm,
        ),
        tc=data.tc,
        ta=data.ta,
        tc_ratio=o.tc_ratio,
        ta_ratio=o.ta_ratio,
        safety_reasons=list(o.safety),
        adoptable=adoptable,
        reasons=reasons,
    )


def _endpoint_reasons(
    o: _ChallengerOutcome, coding_ok: bool, aw_ok: bool, dec: DecisionSpec
) -> list[str]:
    """Say whether the 95% lower bound straddles the margin or excludes it."""
    if coding_ok:
        coding_reason = (
            f"coding NI shown: 95% lower bound {o.coding_diff_ci[0]:.4f} "
            f"excludes the margin -{dec.coding_ni_margin}"
        )
    else:
        coding_reason = (
            f"coding NI not shown: 95% lower bound {o.coding_diff_ci[0]:.4f} "
            f"straddles the margin -{dec.coding_ni_margin}"
        )
    if o.aw_diff.n == 0:
        return [coding_reason, "no paired AW samples"]
    lo = o.aw_diff_ci[0]
    if aw_ok:
        aw_reason = f"AW NI shown: paired 95% lower bound {lo:.4f} excludes -{dec.aw_ni_margin}"
    else:
        aw_reason = (
            f"AW NI not shown: paired 95% lower bound {lo:.4f} straddles -{dec.aw_ni_margin}"
        )
    return [coding_reason, aw_reason]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _yaml_load(path: Path) -> Any:
    import yaml

    return yaml.safe_load(path.read_text())


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m gpumod.benchmarks.decision",
        description=f"Plan and apply the {RULE} rule.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    plan_p = sub.add_parser("plan", help="sample-size check before the run")
    plan_p.add_argument("--protocol", type=Path, required=True)
    final_p = sub.add_parser("final", help="decide from the run's result JSONs")
    final_p.add_argument("--protocol", type=Path, required=True)
    final_p.add_argument("--results-dir", type=Path, required=True)
    final_p.add_argument("--probes", type=Path, required=True)
    final_p.add_argument("--host-events", type=Path, default=None)
    final_p.add_argument("--allow-mixed-protocol", default=None, metavar="REASON")
    out = final_p.add_mutually_exclusive_group(required=True)
    out.add_argument("--write", type=Path, default=None)
    out.add_argument("--check", type=Path, default=None)
    return p


def _cmd_plan(protocol: BenchProtocol, report: PlanReport) -> int:
    dec = _decision(protocol)
    aw_conf = report.aw_configured if report.aw_configured is not None else "full dataset"
    coding_conf = report.coding_configured if report.coding_configured is not None else "n/a"
    sys.stdout.write(
        f"rule {RULE}: alpha_one_sided {report.alpha_one_sided}, "
        f"Holm first step {report.holm_first_step:.5f} (k={report.family_size})\n"
    )
    sys.stdout.write(
        f"AW: n needed k=1 {report.aw_n_k1}, Holm {report.aw_n_holm}; configured {aw_conf}\n"
    )
    sys.stdout.write(
        f"coding: n needed k=1 {report.coding_n_k1}, Holm {report.coding_n_holm}; "
        f"configured {coding_conf}\n"
    )
    if report.underpowered:
        if dec.allow_underpowered is not None:
            sys.stdout.write(f"underpowered, allowed: {dec.allow_underpowered}\n")
            return 0
        sys.stdout.write("UNDERPOWERED for the deciding (Holm first step) n\n")
        return 1
    sys.stdout.write("powered\n")
    return 0


def _collect_stamps(
    protocol: BenchProtocol, results_dir: Path, parser: argparse.ArgumentParser
) -> dict[str, str | None]:
    stamps: dict[str, str | None] = {}
    for arm in protocol.arms:
        for name in (f"result_{arm.id}.json", f"result_agentworld_{arm.id}.json"):
            path = results_dir / name
            key = cwd_relative(path)
            try:
                stamps[key] = result_stamp(json.loads(path.read_text()))
            except OSError as exc:
                parser.error(str(exc))
    return stamps


def _cmd_final(p: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    try:
        protocol = BenchProtocol.model_validate(_yaml_load(args.protocol))
        facts = load_probe_facts(args.probes, args.host_events)
        stamps = _collect_stamps(protocol, args.results_dir, p)
        pc = check_uniform(stamps, allow_mixed=args.allow_mixed_protocol)
        arms_data = {a.id: load_arm_data(args.results_dir, a.id, facts) for a in protocol.arms}
        decision = decide_final(protocol, arms_data)
    except (OSError, ValueError) as exc:  # incl. MixedProtocolError
        sys.stderr.write(f"error: {exc}\n")
        return 2
    if pc.override is not None:
        decision = decision.model_copy(
            update={
                "protocol_override": {
                    "reason": pc.override["reason"],
                    "hashes": pc.override["hashes"],
                }
            }
        )
    recomputed = decision.to_json()
    if args.check is not None:
        try:
            on_disk = json.loads(args.check.read_text())
        except OSError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        diffs = json_diff(recomputed, on_disk)
        if diffs:
            sys.stderr.write(f"MISMATCH {args.check}:\n  " + "\n  ".join(diffs) + "\n")
            return 1
        sys.stdout.write(f"OK {args.check} reproduces: {decision.verdict} ({decision.winner})\n")
        return 0
    assert args.write is not None
    args.write.parent.mkdir(parents=True, exist_ok=True)
    args.write.write_text(json.dumps(recomputed, indent=2) + "\n")
    sys.stdout.write(f"wrote {args.write}: {decision.verdict} (winner {decision.winner})\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.cmd == "plan":
        try:
            protocol = BenchProtocol.model_validate(_yaml_load(args.protocol))
            report = plan(protocol)
        except (OSError, ValueError) as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        return _cmd_plan(protocol, report)
    return _cmd_final(parser, args)


if __name__ == "__main__":
    raise SystemExit(main())
