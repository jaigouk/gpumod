"""Pre-registered verdict for the Qwen4 retune bench (gpumod-bqt2.3).

The rule is the q545 rule unchanged plus two eligibility conditions for ADOPT, with
the operator's rulings of 2026-12-06 (Q1-Q4, bd gpumod-bqt2.3) on the cases the q545
text left open:

- **PASS** = ``summary.stats.min == 100`` AND every coding level present passed.
  The level count is whatever the result JSON holds (25 in the screen, 75 in the
  final); it is never a hard-coded 75.
- **Tc** = mean coding ``duration_seconds``; **Ta** = mean AgentWorld ``gen_seconds``.
- **E1**: AgentWorld mean >= the incumbent's. **E2**: ctx >= the floor, needles found
  at depths 0.1/0.5/0.9 at that ctx and >= 1000 MiB VRAM free, all read from the
  arm's single ``adopted`` row (``status == "ok"``) in ``smoke/probes.jsonl``. The
  incumbent is not subject to E1/E2. A challenger is **adoptable** when it passes
  PASS + E1 + E2. The thresholds are parameterized in :data:`RULES` (see the rule
  presets below); the q545 numbers stay the default.
- ``eligible`` in ``verdict.json`` means E1 AND E2 only. It is **not** the screen
  promotion eligibility (25/25 + E2 + AW >= AW(pi) - 10), which C4 applies via
  :mod:`gpumod.benchmarks.screen_promotion`.
- Cases:

  1. The incumbent passes: a passing challenger wins only if adoptable AND
     Tc < 0.95 * Tc(incumbent) AND Ta <= 1.05 * Ta(incumbent); otherwise KEEP (the
     incumbent wins ties).
  2. The incumbent fails and no challenger is adoptable -> KEEP. Passers that fail
     E1 or E2 never block (Q1), so the screen futility KEEP and this verdict agree.
  3. The incumbent fails and at least one challenger is adoptable -> BLOCKED: re-run
     the incumbent once in the same session (Q2) and pass it as ``incumbent_rerun``
     (refused unless the verdict without it is BLOCKED). E1 keeps comparing with
     the original incumbent's AgentWorld mean, so the re-run decides only PASS, Tc
     and Ta.
     The re-run then stands in for the incumbent: if it passes, case 1 applies
     against it; if it fails again, the best adoptable passer wins (ADOPT). A re-run
     never blocks a second time.

  Several winners -> the pre-registered screen promotion rank decides (Q3): levels
  passed, then coding mean, then AgentWorld mean, then the lowest Tc.

``decide`` works on plain :class:`ArmMetrics`; only :func:`load_arm` and the CLI
touch files. Paths stored in ``verdict.json`` are relative to the cwd (an absolute
path outside it is refused, so no home path lands in a committed file).

Rule presets (:data:`RULES`, picked with ``--rule``; a ``--from-verdict`` recompute
restores the stored one):

- ``q545+E1+E2`` — the rule above.
- ``ru5q:25/25+AW>=pi-10+Tc<=2x+Ta<=2x`` — gpumod-ru5q (pi options screen), pre-
  registered before that screen ran: PASS + E2 as here, but E1 gets a 10-point
  allowance (``AW >= AW(pi) - 10``) and the speed caps are inclusive ``Tc <= 2x``
  and ``Ta <= 2x``. Knowledge arms (``--knowledge-arm``, e.g. the S2 pi-xhigh arm)
  are measured but never adoptable; ``--from-verdict`` restores them from their
  ``KNOWLEDGE_REASON``.

Usage::

    python -m gpumod.benchmarks.verdict --results-dir D --probes D/smoke/probes.jsonl \
        --incumbent qwen38-27b-pi-q4xl-mtp-nb --challenger <id> ... --write D/verdict.json
    # after BLOCKED, with the pi re-run's result JSONs in D/rerun/:
    python -m gpumod.benchmarks.verdict ... --incumbent-rerun D/rerun --write D/verdict.json
    python -m gpumod.benchmarks.verdict --results-dir D --from-verdict D/verdict.json \
        --check D/verdict.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from gpumod.benchmarks.protocol import ProtocolCheck, check_uniform, result_stamp

if TYPE_CHECKING:
    from collections.abc import Sequence

RULE = "q545+E1+E2"
CTX_FLOOR = 131072
VRAM_FREE_FLOOR_MB = 1000
NEEDLE_DEPTHS = frozenset({0.1, 0.5, 0.9})
TC_FACTOR = 0.95
TA_FACTOR = 1.05
RERUN_SUFFIX = "@rerun"

VerdictName = Literal["ADOPT", "KEEP", "BLOCKED"]


@dataclass(frozen=True)
class RuleSpec:
    """One pre-registered decision rule's speed/AgentWorld thresholds.

    ``tc_inclusive``/``ta_inclusive`` pick the comparison the rule text states:
    q545 is ``Tc < 0.95 x`` and ``Ta <= 1.05 x``; the pi options screen (gpumod-ru5q)
    is ``AW >= AW(pi) - 10 AND Tc <= 2x AND Ta <= 2x``.
    """

    tc_factor: float
    tc_inclusive: bool
    ta_factor: float
    ta_inclusive: bool
    aw_allowance: float  # E1 becomes AW >= AW(incumbent) - allowance


RULES: dict[str, RuleSpec] = {
    RULE: RuleSpec(
        tc_factor=TC_FACTOR,
        tc_inclusive=False,
        ta_factor=TA_FACTOR,
        ta_inclusive=True,
        aw_allowance=0.0,
    ),
    # gpumod-ru5q decision rule, pre-registered before the screen ran (bd
    # gpumod-ru5q, groom 2026-12-08). S2 pi-xhigh is a knowledge arm: it is never
    # adoptable regardless of its numbers (passed to decide() separately).
    "ru5q:25/25+AW>=pi-10+Tc<=2x+Ta<=2x": RuleSpec(
        tc_factor=2.0,
        tc_inclusive=True,
        ta_factor=2.0,
        ta_inclusive=True,
        aw_allowance=10.0,
    ),
}
RULE_CHOICES = tuple(sorted(RULES))
KNOWLEDGE_REASON = "KNOWLEDGE arm (pre-registered): never adoptable"


# ---------------------------------------------------------------------------
# Boundary models (input files)
# ---------------------------------------------------------------------------


class _Loose(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _Validation(_Loose):
    passed: bool


class _Level(_Loose):
    duration_seconds: float
    validation: _Validation


class _Iteration(_Loose):
    levels: list[_Level]


class _Stats(_Loose):
    mean: float
    min: int


class _CodingSummary(_Loose):
    stats: _Stats


class CodingResult(_Loose):
    """The parts of a coding ``result_<id>.json`` the rule reads."""

    iterations: list[_Iteration]
    summary: _CodingSummary


class _Overall(_Loose):
    mean: float


class _AWSummary(_Loose):
    overall: _Overall


class _AWRecord(_Loose):
    gen_seconds: float


class AgentWorldResult(_Loose):
    """The parts of a ``result_agentworld_<id>.json`` the rule reads."""

    n_scored: int
    summary: _AWSummary
    records: list[_AWRecord]


class _Needle(_Loose):
    depth: float
    found: bool
    ctx: int | None = None


class ProbeRow(_Loose):
    """One ``smoke/probes.jsonl`` row. Older rows carry no ``arm_id`` and are ignored."""

    arm_id: str | None = None
    status: str | None = None
    adopted: bool | None = None
    ctx: int | None = None
    vram_free_mb: int | None = None
    needles: list[_Needle] | None = None
    reason: str | None = None


# ---------------------------------------------------------------------------
# Output model (pinned verdict.json schema)
# ---------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArmVerdict(_Strict):
    passed: bool
    min_score: int
    levels_passed: int
    levels_total: int
    tc: float
    ta: float
    aw_mean: float
    ctx: int | None
    vram_free_mb: int | None
    needles_ok: bool | None
    eligible: bool
    reasons: list[str]


class _ProtocolRecord(_Strict):
    """The protocol uniformity outcome stamped into verdict.json (gpumod-n40t.1)."""

    hash: str | None
    override: dict[str, Any] | None


class VerdictFile(_Strict):
    """The pinned ``verdict.json`` schema (G9/G10 rely on it).

    ``incumbent_rerun`` (the re-run's results dir) is written only after a BLOCKED
    verdict was resolved by re-running the incumbent; otherwise the key is absent.
    ``protocol`` is written when a uniform hash was found or a mixed override was
    recorded; absent when every result file is legacy (no stamps).
    """

    verdict: VerdictName
    winner: str | None
    incumbent: str
    challengers: list[str]
    ctx_floor: int
    rule: str
    probes: str
    arms: dict[str, ArmVerdict]
    incumbent_rerun: str | None = None
    protocol: _ProtocolRecord | None = None

    def to_json(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        if data["incumbent_rerun"] is None:
            del data["incumbent_rerun"]
        p = data.get("protocol")
        if p is not None and p["hash"] is None and p["override"] is None:
            del data["protocol"]
        return data


# ---------------------------------------------------------------------------
# Domain
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmMetrics:
    """Everything the rule needs about one arm. ``ctx`` etc. come from its adopted row."""

    id: str
    passed: bool
    min_score: int
    levels_passed: int
    levels_total: int
    tc: float
    ta: float
    aw_mean: float
    coding_mean: float
    ctx: int | None
    vram_free_mb: int | None
    needles_ok: bool | None
    # Why there is no E2 data: "abandoned: <reason>", "status ...", or None (no row).
    probe_note: str | None = None


@dataclass(frozen=True)
class Verdict:
    verdict: VerdictName
    winner: str | None
    incumbent: str
    challengers: list[str]
    ctx_floor: int
    arms: dict[str, ArmVerdict] = field(default_factory=dict)

    def to_file(
        self,
        probes: str,
        incumbent_rerun: str | None = None,
        protocol: ProtocolCheck | None = None,
        rule: str = RULE,
    ) -> VerdictFile:
        return VerdictFile(
            verdict=self.verdict,
            winner=self.winner,
            incumbent=self.incumbent,
            challengers=list(self.challengers),
            ctx_floor=self.ctx_floor,
            rule=rule,
            probes=probes,
            arms=self.arms,
            incumbent_rerun=incumbent_rerun,
            protocol=None
            if protocol is None
            else _ProtocolRecord(hash=protocol.hash, override=protocol.override),
        )


def rank_key(arm: ArmMetrics) -> tuple[int, float, float, float]:
    """Screen promotion rank (higher is better): levels, coding mean, AW mean, -Tc."""
    return (arm.levels_passed, arm.coding_mean, arm.aw_mean, -arm.tc)


def _speed_reasons(arm: ArmMetrics, incumbent: ArmMetrics, rule: str = RULE) -> list[str]:
    spec = RULES[rule]
    reasons: list[str] = []
    tc_ok = (
        arm.tc <= spec.tc_factor * incumbent.tc
        if spec.tc_inclusive
        else (arm.tc < spec.tc_factor * incumbent.tc)
    )
    ta_ok = (
        arm.ta <= spec.ta_factor * incumbent.ta
        if spec.ta_inclusive
        else (arm.ta < spec.ta_factor * incumbent.ta)
    )
    if not tc_ok:
        op = "<=" if spec.tc_inclusive else "<"
        reasons.append(f"case 1: Tc {arm.tc:.3f} not {op} {spec.tc_factor} x {incumbent.tc:.3f}")
    if not ta_ok:
        op = "<=" if spec.ta_inclusive else "<"
        reasons.append(f"case 1: Ta {arm.ta:.3f} not {op} {spec.ta_factor} x {incumbent.ta:.3f}")
    return reasons


def e2_reasons(arm: ArmMetrics, ctx_floor: int) -> list[str]:
    """E2 failures from the arm's adopted probe row (empty list = E2 holds)."""
    if arm.ctx is None:
        why = arm.probe_note or "no adopted probe row"
        return [f"E2: {why}"]
    reasons: list[str] = []
    if arm.ctx < ctx_floor:
        reasons.append(f"E2: ctx {arm.ctx} < floor {ctx_floor}")
    if arm.vram_free_mb is None or arm.vram_free_mb < VRAM_FREE_FLOOR_MB:
        reasons.append(f"E2: vram_free_mb {arm.vram_free_mb} < {VRAM_FREE_FLOOR_MB}")
    if arm.needles_ok is not True:
        reasons.append("E2: needles not found at all of 0.1/0.5/0.9 at the adopted ctx")
    return reasons


def _eligibility_reasons(
    arm: ArmMetrics, incumbent: ArmMetrics, ctx_floor: int, rule: str = RULE
) -> list[str]:
    reasons: list[str] = []
    allowance = RULES[rule].aw_allowance
    if arm.aw_mean < incumbent.aw_mean - allowance:
        bar = f"incumbent {incumbent.aw_mean:g}"
        if allowance:
            bar += f" - {allowance:g}"
        reasons.append(f"E1: AgentWorld mean {arm.aw_mean:g} < {bar}")
    return reasons + e2_reasons(arm, ctx_floor)


def _pass_reason(arm: ArmMetrics) -> list[str]:
    if arm.passed:
        return []
    return [f"PASS: failed (min {arm.min_score}, {arm.levels_passed}/{arm.levels_total} levels)"]


def _arm_verdict(arm: ArmMetrics, eligible: bool, reasons: list[str]) -> ArmVerdict:
    return ArmVerdict(
        passed=arm.passed,
        min_score=arm.min_score,
        levels_passed=arm.levels_passed,
        levels_total=arm.levels_total,
        tc=arm.tc,
        ta=arm.ta,
        aw_mean=arm.aw_mean,
        ctx=arm.ctx,
        vram_free_mb=arm.vram_free_mb,
        needles_ok=arm.needles_ok,
        eligible=eligible,
        reasons=reasons,
    )


def decide(
    incumbent: ArmMetrics,
    challengers: Sequence[ArmMetrics],
    *,
    ctx_floor: int = CTX_FLOOR,
    incumbent_rerun: ArmMetrics | None = None,
    rule: str = RULE,
    knowledge_arms: Sequence[str] = (),
) -> Verdict:
    """Apply the pre-registered rule ``rule`` (see ``RULES``) to already-loaded metrics."""
    if incumbent_rerun is not None and incumbent.passed:
        msg = "an incumbent re-run only applies after the incumbent failed PASS (BLOCKED)"
        raise ValueError(msg)
    # E1 always compares with the original incumbent's AgentWorld mean, so the
    # adoptable set that made the verdict BLOCKED is the set the re-run resolves;
    # the re-run only decides PASS, Tc and Ta.
    known = set(knowledge_arms)
    elig = {
        c.id: _eligibility_reasons(c, incumbent, ctx_floor, rule)
        + ([KNOWLEDGE_REASON] if c.id in known else [])
        for c in challengers
    }
    reasons: dict[str, list[str]] = {c.id: _pass_reason(c) + elig[c.id] for c in challengers}
    adoptable = [c for c in challengers if c.id not in known and c.passed and not elig[c.id]]
    if incumbent_rerun is not None and not adoptable:
        msg = "an incumbent re-run only resolves a BLOCKED verdict (no adoptable challenger)"
        raise ValueError(msg)
    ref = incumbent_rerun or incumbent
    ref_reasons = _pass_reason(ref)

    verdict: VerdictName
    winner: str | None
    if ref.passed:
        for c in adoptable:
            reasons[c.id] += _speed_reasons(c, ref, rule)
        qualifying = [c for c in adoptable if not reasons[c.id]]
        if qualifying:
            verdict, winner = "ADOPT", max(qualifying, key=rank_key).id
        else:
            verdict, winner = "KEEP", incumbent.id
    elif not adoptable:
        verdict, winner = "KEEP", incumbent.id
    elif incumbent_rerun is None:
        verdict, winner = "BLOCKED", None
        ref_reasons.append("BLOCKED: re-run the incumbent once (--incumbent-rerun)")
    else:
        verdict, winner = "ADOPT", max(adoptable, key=rank_key).id

    arms: dict[str, ArmVerdict] = {}
    if incumbent_rerun is not None:
        arms[incumbent.id] = _arm_verdict(incumbent, True, _pass_reason(incumbent))
        arms[incumbent.id + RERUN_SUFFIX] = _arm_verdict(incumbent_rerun, True, ref_reasons)
    else:
        arms[incumbent.id] = _arm_verdict(incumbent, True, ref_reasons)
    for c in challengers:
        arms[c.id] = _arm_verdict(c, not elig[c.id], reasons[c.id])
    return Verdict(
        verdict=verdict,
        winner=winner,
        incumbent=incumbent.id,
        challengers=[c.id for c in challengers],
        ctx_floor=ctx_floor,
        arms=arms,
    )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_probes(path: Path) -> list[ProbeRow]:
    """Parse every non-blank line of a ``probes.jsonl`` file."""
    lines = path.read_text().splitlines()
    return [ProbeRow.model_validate(json.loads(line)) for line in lines if line.strip()]


def _probe_fields(
    arm_id: str, probes: Sequence[ProbeRow]
) -> tuple[int | None, int | None, bool | None, str | None]:
    mine = [r for r in probes if r.arm_id == arm_id]
    abandoned = [r for r in mine if r.status == "abandoned"]
    if abandoned:
        return None, None, None, f"abandoned: {abandoned[0].reason or 'no reason given'}"
    adopted = [r for r in mine if r.adopted is True]
    if len(adopted) > 1:
        msg = f"{arm_id}: {len(adopted)} adopted probe rows; exactly one is allowed"
        raise ValueError(msg)
    if not adopted:
        return None, None, None, None
    row = adopted[0]
    if row.status != "ok":
        return None, None, None, f"adopted probe row has status {row.status!r}, not 'ok'"
    found = {n.depth for n in row.needles or [] if n.found and (n.ctx is None or n.ctx == row.ctx)}
    return row.ctx, row.vram_free_mb, found >= NEEDLE_DEPTHS, None


def load_arm(
    results_dir: Path,
    arm_id: str,
    probes: Sequence[ProbeRow],
    *,
    aw_fallback_dir: Path | None = None,
) -> ArmMetrics:
    """Read ``result_<id>.json`` + ``result_agentworld_<id>.json`` and the arm's probe row.

    ``aw_fallback_dir`` supplies the AgentWorld file when ``results_dir`` has none
    (an incumbent re-run that repeated only the coding suite).
    """
    coding = CodingResult.model_validate_json((results_dir / f"result_{arm_id}.json").read_text())
    aw_path = results_dir / f"result_agentworld_{arm_id}.json"
    if not aw_path.exists() and aw_fallback_dir is not None:
        aw_path = aw_fallback_dir / aw_path.name
    aw = AgentWorldResult.model_validate_json(aw_path.read_text())

    levels = [lv for it in coding.iterations for lv in it.levels]
    if not levels:
        msg = f"{arm_id}: no coding levels in result_{arm_id}.json"
        raise ValueError(msg)
    if not aw.records:
        msg = f"{arm_id}: no AgentWorld records in {aw_path.name}"
        raise ValueError(msg)

    levels_passed = sum(lv.validation.passed for lv in levels)
    min_score = coding.summary.stats.min
    ctx, vram_free_mb, needles_ok, note = _probe_fields(arm_id, probes)
    return ArmMetrics(
        id=arm_id,
        passed=min_score == 100 and levels_passed == len(levels),
        min_score=min_score,
        levels_passed=levels_passed,
        levels_total=len(levels),
        tc=sum(lv.duration_seconds for lv in levels) / len(levels),
        ta=sum(r.gen_seconds for r in aw.records) / len(aw.records),
        aw_mean=aw.summary.overall.mean,
        coding_mean=coding.summary.stats.mean,
        ctx=ctx,
        vram_free_mb=vram_free_mb,
        needles_ok=needles_ok,
        probe_note=note,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m gpumod.benchmarks.verdict",
        description=f"Apply the pre-registered {RULE} rule to bench result JSONs.",
    )
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument(
        "--probes",
        type=Path,
        default=None,
        help="probes.jsonl (default: the --from-verdict file's, else <results-dir>/smoke/)",
    )
    p.add_argument("--incumbent", default=None)
    p.add_argument("--challenger", action="append", default=None, dest="challengers")
    p.add_argument(
        "--incumbent-rerun",
        type=Path,
        default=None,
        help="dir with the incumbent re-run's result JSONs (resolves a BLOCKED verdict)",
    )
    p.add_argument("--ctx-floor", type=int, default=None, help=f"default {CTX_FLOOR}")
    p.add_argument(
        "--rule",
        choices=RULE_CHOICES,
        default=None,
        help=f"pre-registered rule preset (default {RULE}; --from-verdict restores it)",
    )
    p.add_argument(
        "--knowledge-arm",
        action="append",
        default=None,
        dest="knowledge_arms",
        metavar="ID",
        help="challenger id pre-registered as a knowledge arm: measured, never adoptable",
    )
    p.add_argument(
        "--allow-mixed-protocol",
        default=None,
        metavar="REASON",
        help="record this reason instead of refusing mixed protocol stamps",
    )
    p.add_argument("--from-verdict", type=Path, default=None)
    out = p.add_mutually_exclusive_group()
    out.add_argument("--write", type=Path, default=None)
    out.add_argument("--check", type=Path, default=None)
    return p


def cwd_relative(path: Path) -> str:
    """``path`` as stored in verdict.json / promotion.json: relative to the cwd, never absolute."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        msg = f"{path} is outside the cwd; run from the repo root with a relative path"
        raise ValueError(msg) from None


def _collect_stamps(
    coding_paths: Sequence[Path], aw_paths: Sequence[Path]
) -> dict[str, str | None]:
    """Read every result file's protocol stamp (gpumod-n40t.1).

    Legacy files (no ``protocol`` block) stamp ``None``; a missing file was
    already reported by ``load_arm``.
    """
    stamps: dict[str, str | None] = {}
    for p in (*coding_paths, *aw_paths):
        stamps[str(p)] = result_stamp(json.loads(p.read_text()))
    return stamps


def refuse_unregistered(path: Path, *fields: tuple[str, float, float | None, float]) -> str:
    """The refusal for a value read from ``path`` that is not the pre-registered one.

    Each field is ``(name, value, flag, preregistered)``; ``flag`` is the CLI value
    (``None`` when absent). A value taken from the file (no flag) that differs from
    the pre-registered one is refused; passing the flag makes the deviation deliberate
    (gpumod-t7x0). Returns the stderr text, or ``""`` when nothing is refused.
    """
    lines = [
        f"MISMATCH {path}: {name} {value:g} is not the pre-registered {pre:g}; "
        f"pass --{name.replace('_', '-')} {value:g} to check a deliberate deviation\n"
        for name, value, flag, pre in fields
        if flag is None and value != pre
    ]
    return "".join(lines)


def json_diff(expected: dict[str, Any], actual: dict[str, Any], prefix: str = "") -> list[str]:
    diffs: list[str] = []
    for key in sorted(set(expected) | set(actual)):
        a, b = expected.get(key), actual.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            diffs += json_diff(a, b, f"{prefix}{key}.")
        elif a != b:
            diffs.append(f"{prefix}{key}: file={b!r} recomputed={a!r}")
    return diffs


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    try:
        prior = (
            VerdictFile.model_validate_json(args.from_verdict.read_text())
            if args.from_verdict
            else None
        )
        incumbent = args.incumbent or (prior.incumbent if prior else None)
        challengers = args.challengers or (prior.challengers if prior else None)
        if not incumbent or not challengers:
            parser.error("--incumbent and --challenger are required without --from-verdict")
        ctx_floor = (
            args.ctx_floor
            if args.ctx_floor is not None
            else (prior.ctx_floor if prior else CTX_FLOOR)
        )
        if prior is not None:
            refusal = refuse_unregistered(
                args.from_verdict, ("ctx_floor", ctx_floor, args.ctx_floor, CTX_FLOOR)
            )
            if refusal:
                sys.stderr.write(refusal)
                return 1
        rule = args.rule or (prior.rule if prior else RULE)
        knowledge = args.knowledge_arms or (
            [a for a, arm in prior.arms.items() if KNOWLEDGE_REASON in arm.reasons]
            if prior
            else []
        )
        probes_path = args.probes or (
            Path(prior.probes) if prior else args.results_dir / "smoke" / "probes.jsonl"
        )
        rerun_dir = args.incumbent_rerun or (
            Path(prior.incumbent_rerun) if prior and prior.incumbent_rerun else None
        )
        probes_str = cwd_relative(probes_path)
        rerun_str = cwd_relative(rerun_dir) if rerun_dir else None

        probes = load_probes(probes_path)
        inc = load_arm(args.results_dir, incumbent, probes)
        rerun = (
            load_arm(rerun_dir, incumbent, [], aw_fallback_dir=args.results_dir)
            if rerun_dir
            else None
        )
        chs = [load_arm(args.results_dir, c, probes) for c in challengers]
        result = decide(
            inc,
            chs,
            ctx_floor=ctx_floor,
            incumbent_rerun=rerun,
            rule=rule,
            knowledge_arms=knowledge,
        )
        # gpumod-n40t.1: every loaded result file must carry the same protocol
        # stamp (legacy = no stamp). Mixed stamps raise unless a reason was given.
        coding_paths = [args.results_dir / f"result_{incumbent}.json"]
        aw_paths = [args.results_dir / f"result_agentworld_{incumbent}.json"]
        if rerun_dir:
            coding_paths.append(rerun_dir / f"result_{incumbent}.json")
        for c in challengers:
            coding_paths.append(args.results_dir / f"result_{c}.json")
            aw_paths.append(args.results_dir / f"result_agentworld_{c}.json")
        pc = check_uniform(
            _collect_stamps(coding_paths, aw_paths), allow_mixed=args.allow_mixed_protocol
        )
        recomputed = result.to_file(probes_str, rerun_str, protocol=pc, rule=rule).to_json()

        if args.check:
            on_disk = VerdictFile.model_validate_json(args.check.read_text()).to_json()
            diffs = json_diff(recomputed, on_disk)
            if diffs:
                sys.stderr.write(f"MISMATCH {args.check}:\n  " + "\n  ".join(diffs) + "\n")
                return 1
            sys.stdout.write(f"OK {args.check} reproduces: {result.verdict} ({result.winner})\n")
            return 0
    except (OSError, ValueError, ValidationError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    text = json.dumps(recomputed, indent=2) + "\n"
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(text)
        sys.stdout.write(f"wrote {args.write}: {result.verdict} (winner {result.winner})\n")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
