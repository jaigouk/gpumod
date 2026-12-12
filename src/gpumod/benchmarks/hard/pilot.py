"""Hard-suite pilot summary: paired sd, s/item, n, suite B go/no-go, knobs (gpumod-t7rl).

Pure apart from :func:`summarize` (one directory read). Every constant here is
pre-registered in ``docs/benchmarks/20261212_hard_suite_pilot/PREREG.md`` and
must not change after the window starts.

Operator rulings 2026-12-12:

* R-proj: the projected suite B paired sd is ``max(sd_A, sd_C)``; suite B is
  GO only if that value is ``<= B_SD_THRESHOLD``. If either suite has no sd
  (fewer than two pairs) there is no projection and the decision is NO-GO.
* R-knob: per-family knob decisions are *recorded* only, from the challenger
  (the evaluated arm) only; the incumbent's family means are reported but never
  feed :func:`knob_action` (FINDINGS Q1: do not calibrate on the incumbent).

Missing keys are counted, never imputed (``stats.paired_diff``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

from gpumod.benchmarks.hard.results import load_hard_results
from gpumod.benchmarks.stats import n_paired_ni, paired_diff

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from gpumod.benchmarks.hard.protocol import SuiteId
    from gpumod.benchmarks.hard.results import HardItemResult, HardResults, PairedKey

NI_MARGIN: Final = 0.10  # ruling R2
ALPHA_ONE_SIDED: Final = 0.05  # ruling R2
POWER: Final = 0.80  # ruling R2
B_SD_THRESHOLD: Final = 0.35  # FINDINGS TL;DR / E4 exit
B_SD_SOURCES: Final[tuple[SuiteId, ...]] = ("A", "C")  # R-proj: max over these suites
KNOB_HIGH: Final = 0.80  # challenger family mean above this -> make the family harder
KNOB_LOW: Final = 0.30  # challenger family mean below this -> make the family easier
PILOT_SUITES: Final[tuple[SuiteId, ...]] = ("A", "C")
_DP: Final = 4

B_RULE_TEXT: Final = (
    "Suite B (gpumod-evnw) is GO only if the projected suite B paired sd, "
    "max(suite A paired sd, suite C paired sd), is <= 0.35; "
    "otherwise (including when either sd is missing) it is NO-GO."
)
KNOB_RULE_TEXT: Final = (
    "Per suite A family, from the challenger arm only: family mean > 0.80 -> harder, "
    "< 0.30 -> easier, otherwise keep. Recorded only; no family file is edited."
)

Decision = Literal["GO", "NO-GO"]
KnobAction = Literal["harder", "keep", "easier", "no data"]


@dataclass(frozen=True)
class SuiteSummary:
    suite: str
    n_paired: int
    missing: int  # keys present for one arm only (both directions)
    mean_incumbent: float | None  # over the paired keys
    mean_challenger: float | None  # over the paired keys
    diff_mean: float | None  # challenger - incumbent
    diff_sd: float | None
    s_per_item: Mapping[str, float | None]  # arm -> mean duration_s over its records
    n_required: int | None  # n_paired_ni(diff_sd, NI_MARGIN, ...)
    wall_min_per_arm: Mapping[str, float | None]  # n_required * s_per_item / 60


@dataclass(frozen=True)
class FamilyRow:
    family: str
    challenger_mean: float | None
    incumbent_mean: float | None
    knob_action: KnobAction


@dataclass(frozen=True)
class PilotSummary:
    incumbent: str
    challenger: str
    hard_protocol_hash: str
    suites: tuple[SuiteSummary, ...]
    families: tuple[FamilyRow, ...]
    projected_b_sd: float | None
    b_decision: Decision


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _records(results: HardResults, suite: SuiteId, arm: str) -> tuple[HardItemResult, ...]:
    f = results.files.get((suite, arm))
    return f.items if f is not None else ()


def _scores(results: HardResults, suite: SuiteId, arm: str) -> dict[PairedKey, float]:
    return {i.key: i.score for i in _records(results, suite, arm)}


def n_required(sd: float | None) -> int | None:
    """Paired n for the NI test at the R2 parameters; None without an sd."""
    if sd is None:
        return None
    return n_paired_ni(sd, NI_MARGIN, alpha_one_sided=ALPHA_ONE_SIDED, power=POWER)


def summarize_suite(
    results: HardResults, suite: SuiteId, incumbent: str, challenger: str
) -> SuiteSummary:
    inc = _scores(results, suite, incumbent)
    cha = _scores(results, suite, challenger)
    d = paired_diff(inc, cha)
    shared = [k for k in inc if k in cha]
    s_per_item = {
        arm: _mean(
            [i.duration_s for i in _records(results, suite, arm) if i.duration_s is not None]
        )
        for arm in (incumbent, challenger)
    }
    n = n_required(d.sd)
    wall = {
        arm: (n * s / 60 if n is not None and s is not None else None)
        for arm, s in s_per_item.items()
    }
    return SuiteSummary(
        suite=suite,
        n_paired=d.n,
        missing=d.missing_in_a + d.missing_in_b,
        mean_incumbent=_mean([inc[k] for k in shared]),
        mean_challenger=_mean([cha[k] for k in shared]),
        diff_mean=d.mean if d.n else None,
        diff_sd=d.sd,
        s_per_item=s_per_item,
        n_required=n,
        wall_min_per_arm=wall,
    )


def project_b_sd(suites: Sequence[SuiteSummary]) -> float | None:
    """R-proj: ``max`` of the paired sd of every suite in :data:`B_SD_SOURCES`.

    None when a source suite is absent or has no sd.
    """
    by = {s.suite: s.diff_sd for s in suites}
    sds = [by.get(src) for src in B_SD_SOURCES]
    if any(sd is None for sd in sds):
        return None
    return max(sd for sd in sds if sd is not None)


def decide_b(projected_sd: float | None) -> Decision:
    """GO iff there is a projection and it is ``<= B_SD_THRESHOLD``."""
    return "GO" if projected_sd is not None and projected_sd <= B_SD_THRESHOLD else "NO-GO"


def knob_action(challenger_mean: float | None) -> KnobAction:
    if challenger_mean is None:
        return "no data"
    if challenger_mean > KNOB_HIGH:
        return "harder"
    if challenger_mean < KNOB_LOW:
        return "easier"
    return "keep"


def _family_means(results: HardResults, arm: str) -> dict[str, float | None]:
    by: dict[str, list[float]] = {}
    for i in _records(results, "A", arm):
        by.setdefault(i.key[0], []).append(i.score)
    return {fam: _mean(xs) for fam, xs in by.items()}


def family_rows(results: HardResults, *, incumbent: str, challenger: str) -> tuple[FamilyRow, ...]:
    """Suite A family means; the knob action comes from the challenger ONLY."""
    cha = _family_means(results, challenger)
    inc = _family_means(results, incumbent)
    return tuple(
        FamilyRow(
            family=fam,
            challenger_mean=cha.get(fam),
            incumbent_mean=inc.get(fam),
            knob_action=knob_action(cha.get(fam)),
        )
        for fam in sorted(cha.keys() | inc.keys())
    )


def summarize_results(results: HardResults, *, incumbent: str, challenger: str) -> PilotSummary:
    suites = tuple(summarize_suite(results, s, incumbent, challenger) for s in PILOT_SUITES)
    projected = project_b_sd(suites)
    return PilotSummary(
        incumbent=incumbent,
        challenger=challenger,
        hard_protocol_hash=results.hard_protocol_hash,
        suites=suites,
        families=family_rows(results, incumbent=incumbent, challenger=challenger),
        projected_b_sd=projected,
        b_decision=decide_b(projected),
    )


def summarize(hard_dir: Path, *, incumbent: str, challenger: str) -> PilotSummary:
    """Load ``hard_dir`` (E1 layout) and summarise it."""
    return summarize_results(
        load_hard_results(hard_dir), incumbent=incumbent, challenger=challenger
    )


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, _DP) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_round(v) for v in obj]
    return obj


def _suite_dict(s: SuiteSummary) -> dict[str, Any]:
    return {
        "suite": s.suite,
        "n_paired": s.n_paired,
        "missing": s.missing,
        "mean_incumbent": s.mean_incumbent,
        "mean_challenger": s.mean_challenger,
        "diff_mean": s.diff_mean,
        "diff_sd": s.diff_sd,
        "s_per_item": dict(s.s_per_item),
        "n_required": s.n_required,
        "wall_min_per_arm": dict(s.wall_min_per_arm),
    }


def to_json(s: PilotSummary) -> str:
    """Stable JSON: sorted keys, indent 2, floats rounded to 4 dp, trailing newline."""
    data = {
        "incumbent": s.incumbent,
        "challenger": s.challenger,
        "hard_protocol_hash": s.hard_protocol_hash,
        "suites": [_suite_dict(x) for x in s.suites],
        "families": [
            {
                "family": f.family,
                "challenger_mean": f.challenger_mean,
                "incumbent_mean": f.incumbent_mean,
                "knob_action": f.knob_action,
            }
            for f in s.families
        ],
        "projected_b_sd": s.projected_b_sd,
        "b_decision": s.b_decision,
        "rules": {
            "ni_margin": NI_MARGIN,
            "alpha_one_sided": ALPHA_ONE_SIDED,
            "power": POWER,
            "b_sd_threshold": B_SD_THRESHOLD,
            "b_sd_sources": list(B_SD_SOURCES),
            "knob_high": KNOB_HIGH,
            "knob_low": KNOB_LOW,
            "b_rule": B_RULE_TEXT,
            "knob_rule": KNOB_RULE_TEXT,
        },
    }
    return json.dumps(_round(data), indent=2, sort_keys=True) + "\n"


def _f(x: float | None, dp: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{dp}f}"


def _i(x: int | None) -> str:
    return "n/a" if x is None else str(x)


def render_markdown(s: PilotSummary) -> str:
    """Suites table, family table and the B decision with its rule text."""
    inc, cha = s.incumbent, s.challenger
    lines = [
        "## Pilot summary",
        "",
        f"- incumbent: `{inc}`",
        f"- challenger (evaluated arm): `{cha}`",
        f"- hard protocol: `{s.hard_protocol_hash}`",
        "",
        "### Paired differences (challenger - incumbent)",
        "",
        "| Suite | n paired | missing | mean inc | mean cha | diff mean | diff sd | "
        "s/item inc | s/item cha | n required | wall min/arm inc | wall min/arm cha |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {x.suite} | {x.n_paired} | {x.missing} | {_f(x.mean_incumbent)} | "
        f"{_f(x.mean_challenger)} | {_f(x.diff_mean)} | {_f(x.diff_sd)} | "
        f"{_f(x.s_per_item.get(inc), 1)} | {_f(x.s_per_item.get(cha), 1)} | "
        f"{_i(x.n_required)} | {_f(x.wall_min_per_arm.get(inc), 1)} | "
        f"{_f(x.wall_min_per_arm.get(cha), 1)} |"
        for x in s.suites
    )
    lines += [
        "",
        f"n required: `n_paired_ni(sd, margin={NI_MARGIN}, alpha_one_sided={ALPHA_ONE_SIDED}, "
        f"power={POWER})`.",
        "",
        "### Suite A family knobs (recorded only)",
        "",
        KNOB_RULE_TEXT,
        "",
        "| Family | challenger mean | incumbent mean | knob action |",
        "|---|---|---|---|",
    ]
    for f in s.families:
        lines.append(
            f"| {f.family} | {_f(f.challenger_mean)} | {_f(f.incumbent_mean)} | {f.knob_action} |"
        )
    if not s.families:
        lines.append("| (no suite A data) | n/a | n/a | no data |")
    lines += [
        "",
        "### Suite B go/no-go",
        "",
        B_RULE_TEXT,
        "",
        f"Projected suite B paired sd: {_f(s.projected_b_sd)} -> **{s.b_decision}**",
        "",
    ]
    return "\n".join(lines)
