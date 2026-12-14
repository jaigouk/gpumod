"""Pre-registered Stage 2 -> 3 screen promotion for the Qwen4 retune (gpumod-bqt2.4).

:mod:`gpumod.benchmarks.verdict` applies the final rule; this module applies only the
screen promotion that decides which challengers reach the final run:

- **Promotion-eligible** = every coding level present passed (25/25 in the screen)
  AND E2 (``verdict.e2_reasons``: the arm's adopted ``smoke/probes.jsonl`` row has
  ctx >= the floor, >= 1000 MiB free and all needles found) AND AgentWorld mean >=
  ``aw_bar`` = the incumbent's AgentWorld mean - ``aw_allowance`` (10).
- Eligible arms are ranked by ``verdict.rank_key`` (descending); the **finalists**
  are the top <= 2. No eligible arm -> **futility** (KEEP the incumbent).
- The incumbent is never promoted: it is listed in ``arms`` with ``eligible`` false.

This eligibility is not the ``eligible`` of ``verdict.json`` (E1 and E2 only).
:func:`promote` works on plain :class:`~gpumod.benchmarks.verdict.ArmMetrics`; only
the CLI touches files. Paths are stored relative to the cwd. Usage::

    python -m gpumod.benchmarks.screen_promotion --results-dir D/screen \\
        --probes D/smoke/probes.jsonl --incumbent qwen38-27b-pi-q4xl-mtp-nb \\
        --challenger <id> ... --write D/screen/promotion.json
    python -m gpumod.benchmarks.screen_promotion --results-dir D/screen \\
        --check D/screen/promotion.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, ValidationError

from gpumod.benchmarks.verdict import (
    CTX_FLOOR,
    ArmMetrics,
    cwd_relative,
    e2_reasons,
    json_diff,
    load_arm,
    load_probes,
    rank_key,
    refuse_unregistered,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

AW_ALLOWANCE = 10.0


def rule_for(aw_allowance: float) -> str:
    """The promotion rule string; the one owner of its format (gpumod-t7x0)."""
    return f"screen:25/25+E2+AW>=pi-{aw_allowance:g}"


RULE = rule_for(AW_ALLOWANCE)
MAX_FINALISTS = 2
INCUMBENT_REASON = "incumbent: not subject to promotion"


# ---------------------------------------------------------------------------
# Output model (pinned promotion.json schema)
# ---------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArmPromotion(_Strict):
    eligible: bool
    rank: int | None
    levels_passed: int
    levels_total: int
    coding_mean: float
    aw_mean: float
    tc: float
    reasons: list[str]


class PromotionFile(_Strict):
    """The pinned ``promotion.json`` schema (G16/G17 rely on it)."""

    rule: str
    incumbent: str
    challengers: list[str]
    ctx_floor: int
    aw_allowance: float
    aw_bar: float
    probes: str
    arms: dict[str, ArmPromotion]
    ranked: list[str]
    finalists: list[str]
    futility: bool


# ---------------------------------------------------------------------------
# Domain
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Promotion:
    incumbent: str
    challengers: list[str]
    ctx_floor: int
    aw_allowance: float
    aw_bar: float
    arms: dict[str, ArmPromotion]
    ranked: list[str]
    finalists: list[str]
    futility: bool

    def to_file(self, probes: str) -> PromotionFile:
        return PromotionFile(
            rule=rule_for(self.aw_allowance),
            incumbent=self.incumbent,
            challengers=list(self.challengers),
            ctx_floor=self.ctx_floor,
            aw_allowance=self.aw_allowance,
            aw_bar=self.aw_bar,
            probes=probes,
            arms=self.arms,
            ranked=list(self.ranked),
            finalists=list(self.finalists),
            futility=self.futility,
        )


def _reasons(arm: ArmMetrics, aw_bar: float, ctx_floor: int) -> list[str]:
    reasons: list[str] = []
    if arm.levels_passed != arm.levels_total:
        reasons.append(f"levels: {arm.levels_passed}/{arm.levels_total} passed (need all)")
    reasons += e2_reasons(arm, ctx_floor)
    if arm.aw_mean < aw_bar:
        reasons.append(f"AW: mean {arm.aw_mean:g} < bar {aw_bar:g}")
    return reasons


def _arm_promotion(
    arm: ArmMetrics, eligible: bool, rank: int | None, reasons: list[str]
) -> ArmPromotion:
    return ArmPromotion(
        eligible=eligible,
        rank=rank,
        levels_passed=arm.levels_passed,
        levels_total=arm.levels_total,
        coding_mean=arm.coding_mean,
        aw_mean=arm.aw_mean,
        tc=arm.tc,
        reasons=reasons,
    )


def promote(
    incumbent: ArmMetrics,
    challengers: Sequence[ArmMetrics],
    *,
    ctx_floor: int = CTX_FLOOR,
    aw_allowance: float = AW_ALLOWANCE,
) -> Promotion:
    """Apply the pre-registered screen promotion (module docstring) to loaded metrics."""
    ids = [c.id for c in challengers]
    if incumbent.id in ids:
        msg = f"the incumbent {incumbent.id} cannot also be a challenger"
        raise ValueError(msg)
    if len(set(ids)) != len(ids):
        msg = f"duplicate challenger ids: {ids}"
        raise ValueError(msg)

    aw_bar = incumbent.aw_mean - aw_allowance
    reasons = {c.id: _reasons(c, aw_bar, ctx_floor) for c in challengers}
    eligible = [c for c in challengers if not reasons[c.id]]
    ranked = [c.id for c in sorted(eligible, key=rank_key, reverse=True)]
    rank = {arm_id: i + 1 for i, arm_id in enumerate(ranked)}

    arms = {incumbent.id: _arm_promotion(incumbent, False, None, [INCUMBENT_REASON])}
    for c in challengers:
        arms[c.id] = _arm_promotion(c, not reasons[c.id], rank.get(c.id), reasons[c.id])
    return Promotion(
        incumbent=incumbent.id,
        challengers=ids,
        ctx_floor=ctx_floor,
        aw_allowance=aw_allowance,
        aw_bar=aw_bar,
        arms=arms,
        ranked=ranked,
        finalists=ranked[:MAX_FINALISTS],
        futility=not ranked,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m gpumod.benchmarks.screen_promotion",
        description=f"Apply the pre-registered {RULE} screen promotion to result JSONs.",
    )
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument(
        "--probes",
        type=Path,
        default=None,
        help="probes.jsonl (default: the --check file's, else <results-dir>/smoke/)",
    )
    p.add_argument("--incumbent", default=None)
    p.add_argument("--challenger", action="append", default=None, dest="challengers")
    p.add_argument("--ctx-floor", type=int, default=None, help=f"default {CTX_FLOOR}")
    p.add_argument("--aw-allowance", type=float, default=None, help=f"default {AW_ALLOWANCE:g}")
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--write", type=Path, default=None)
    out.add_argument("--check", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    try:
        prior = PromotionFile.model_validate_json(args.check.read_text()) if args.check else None
        incumbent = args.incumbent or (prior.incumbent if prior else None)
        challengers = args.challengers or (prior.challengers if prior else None)
        if not incumbent or not challengers:
            parser.error("--incumbent and --challenger are required with --write")
        ctx_floor = (
            args.ctx_floor
            if args.ctx_floor is not None
            else (prior.ctx_floor if prior else CTX_FLOOR)
        )
        aw_allowance = (
            args.aw_allowance
            if args.aw_allowance is not None
            else (prior.aw_allowance if prior else AW_ALLOWANCE)
        )
        if prior is not None:
            refusal = refuse_unregistered(
                args.check,
                ("aw_allowance", aw_allowance, args.aw_allowance, AW_ALLOWANCE),
                ("ctx_floor", ctx_floor, args.ctx_floor, CTX_FLOOR),
            )
            if refusal:
                sys.stderr.write(refusal)
                return 1
        probes_path = args.probes or (
            Path(prior.probes) if prior else args.results_dir / "smoke" / "probes.jsonl"
        )
        probes_str = cwd_relative(probes_path)

        probes = load_probes(probes_path)
        inc = load_arm(args.results_dir, incumbent, probes)
        chs = [load_arm(args.results_dir, c, probes) for c in challengers]
        result = promote(inc, chs, ctx_floor=ctx_floor, aw_allowance=aw_allowance)
        recomputed = result.to_file(probes_str).model_dump(mode="json")

        if prior is not None:
            diffs = json_diff(recomputed, prior.model_dump(mode="json"))
            if diffs:
                sys.stderr.write(f"MISMATCH {args.check}:\n  " + "\n  ".join(diffs) + "\n")
                return 1
            sys.stdout.write(f"OK {args.check} reproduces: finalists {result.finalists}\n")
            return 0
    except (OSError, ValueError, ValidationError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    args.write.parent.mkdir(parents=True, exist_ok=True)
    args.write.write_text(json.dumps(recomputed, indent=2) + "\n")
    sys.stdout.write(
        f"wrote {args.write}: finalists {result.finalists} (futility {result.futility})\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
