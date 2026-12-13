"""Dedicated-report generator (gpumod-n40t.7): the README decision report.

Renders the q545-layout README with every numeric table generated from the
run's committed inputs — the protocol (R1), ``decision.json`` (R2),
``triage.json`` (R3b) and the launch-check rows (R4) — so no number is typed by
hand. Hand-written interpretation lives only in ``prose`` blocks; every
generated table lives in a ``gen`` block::

    <!-- gen:results -->
    | Arm | ...
    <!-- /gen:results -->

    <!-- prose:caveats -->
    (hand-written interpretation)
    <!-- /prose:caveats -->

``--write`` merges a fresh render into an existing README (prose blocks are
kept byte-for-byte; generated blocks are replaced); ``--check`` fails when a
gen block is stale or when a decimal/percent in prose (or in a verbatim
appendix file) is not backed by a generated block.

An appendix (``--appendix NAME=PATH``) adds a ``gen:appendix-NAME`` block after
"Verdict": a directory renders a backed table labelled "not deciding" when its
stamped protocol hash differs from ``protocol_hash(P)``; a committed file is
included verbatim and byte-checked on ``--check``.

``--hard DIR`` (gpumod-qbtj) adds a ``gen:hard`` block under the heading
"Harder suite (descriptive, not deciding)", between "Verdict" and the
appendices. DIR is a harder-suite results directory in the E1 layout
(``hard_<suite>_<arm>.json`` files, usually ``<bench_dir>/hard/``). Per suite
and arm it shows the mean score and item count, the challenger-minus-incumbent
paired diff with a 95% paired t CI, the paired n and the missing keys (listed,
never imputed). It never enters the decision rule and carries no p-value. The
parent protocol hash is labelled "matches" or "differs" against this run's
protocol. A mixed-hash or empty dir, a duplicate key or an arm that is not a
protocol arm is an input error (exit 2). Without ``--hard`` nothing changes; a
README that already has ``gen:hard`` then fails ``--check`` ("unknown gen block
hard", exit 1) and ``--write`` refuses it ("unexpected gen block(s)", exit 2).

CLI::

    python -m gpumod.benchmarks.dedicated_report --bench-dir D --protocol P \
        --decision J [--triage T] [--probes F] [--launch-checks L] \
        [--appendix NAME=PATH]... [--hard DIR] (--write README | --check README)

Exit codes: 0 ok, 1 ``--check`` mismatch, 2 input error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gpumod.benchmarks.coding.failure_triage import TriageFile
from gpumod.benchmarks.decision import (
    RULE,
    DecisionFile,
    load_probe_facts,
)
from gpumod.benchmarks.engine_argv import LaunchCheckRow
from gpumod.benchmarks.hard.results import load_hard_results
from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.benchmarks.protocol import load_protocol, protocol_hash
from gpumod.benchmarks.stats import mean_ci, paired_ci, paired_diff

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from gpumod.benchmarks.decision import ProbeFacts
    from gpumod.benchmarks.hard.results import HardItemResult
    from gpumod.benchmarks.protocol import BenchProtocol
    from gpumod.benchmarks.stats import PairedDiff

# ---------------------------------------------------------------------------
# Block grammar
# ---------------------------------------------------------------------------

GEN_RE = re.compile(
    r"<!-- gen:(?P<name>[a-z0-9_-]+)(?: source=(?P<source>[^\n>]+))? -->\n"
    r"(?P<body>.*?)<!-- /gen:(?P=name) -->",
    re.DOTALL,
)
PROSE_RE = re.compile(
    r"<!-- prose:(?P<name>[a-z0-9_-]+) -->\n(?P<body>.*?)<!-- /prose:(?P=name) -->",
    re.DOTALL,
)

#: Rendered marker for a verbatim file appendix: ``verbatim:<source>\n<body>``;
#: :func:`_gen_block` turns it into the ``source=`` marker attribute.
_VERBATIM_PREFIX = "verbatim:"

#: The failures gen body when ``--triage`` was not given. ``--check`` refuses
#: to bless a README that says this — C6b must run triage.
NO_TRIAGE = "triage not run\n"

_PROSE_PLACEHOLDER = "<!-- write interpretation here -->\n"
_DASH = "—"

# Dotted version strings (llama.cpp v1.1.1) are dropped before scanning; then
# decimals and percents are tokens, bare integers are exempt. A token ends at
# anything but a word char or a "."+digit, so a sentence-final period
# ("averaged 0.717.") is punctuation, not part of the number (gpumod-t9zu).
_VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:\.\d+)*")
_NUM_END = r"(?!\w|\.\d)"
_NUMBER_RE = re.compile(rf"(?<![\w.])-?\d+\.\d+%?{_NUM_END}|(?<![\w.])-?\d+%")


def prose_numbers(prose: str) -> set[str]:
    """The decimal/percent tokens a prose block must have backed."""
    return set(_NUMBER_RE.findall(_VERSION_RE.sub(" ", prose)))


def backed(num: str, gen_text: str) -> bool:
    """Is ``num`` present in ``gen_text`` as a whole token?"""
    return re.search(rf"(?<![\w.]){re.escape(num)}{_NUM_END}", gen_text) is not None


# ---------------------------------------------------------------------------
# Sections (order = the q545 layout)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Section:
    """One README section: a heading, an optional gen block and prose block."""

    name: str  # the markdown heading ("title"/"intro" are heading-less)
    gen: str | None = None
    prose: str | None = None


SECTIONS: tuple[Section, ...] = (
    Section("title", gen="title"),
    Section("intro", prose="question"),
    Section("Arms", gen="arms"),
    Section("Decision rule (set before the run)", gen="rule"),
    Section("Context per arm", gen="context"),
    Section("Setup", gen="setup"),
    Section("Method", gen="method"),
    Section("Results", gen="results"),
    Section("Where the levels fail", gen="failures"),
    Section("Launch checks", gen="launch"),
    Section("Caveats", gen="override", prose="caveats"),
    Section("Verdict", gen="verdict", prose="verdict-notes"),
)

_NO_HEADING = frozenset({"title", "intro"})
_PROSE_NAMES = frozenset(s.prose for s in SECTIONS if s.prose)

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AppendixRow:
    """One arm's appendix numbers from a directory of result JSONs."""

    arm: str
    hash: str | None
    aw_mean: float | None
    aw_ci: tuple[float, float] | None
    aw_n: int
    coding_mean: float | None


@dataclass(frozen=True)
class DirAppendix:
    rows: tuple[AppendixRow, ...]


@dataclass(frozen=True)
class FileAppendix:
    source: str  # bench-dir-relative display path
    content: str


AppendixData = DirAppendix | FileAppendix

HardKey = tuple[str, ...]
HARD_GEN = "hard"
HARD_HEADING = "Harder suite (descriptive, not deciding)"


@dataclass(frozen=True)
class HardData:
    """Harder-suite scores for the descriptive ``gen:hard`` block (gpumod-qbtj)."""

    hard_protocol_hash: str
    parent_protocol_hash: str
    # suite -> arm -> paired key -> score in [0, 1]; keys inserted sorted
    scores: Mapping[str, Mapping[str, Mapping[HardKey, float]]]


def hard_data_from_items(
    items: Iterable[tuple[str, HardItemResult]],
    *,
    hard_protocol_hash: str,
    parent_protocol_hash: str,
) -> HardData:
    """Group ``(arm, item)`` pairs by suite/arm; a duplicate (suite, arm, key) raises."""
    grouped: dict[str, dict[str, dict[HardKey, float]]] = {}
    for arm, item in items:
        keyed = grouped.setdefault(item.suite, {}).setdefault(arm, {})
        if item.key in keyed:
            raise ValueError(
                f"duplicate hard key {'/'.join(item.key)} for suite {item.suite}, arm {arm}"
            )
        keyed[item.key] = item.score
    scores = {
        suite: {arm: dict(sorted(keyed.items())) for arm, keyed in sorted(arms.items())}
        for suite, arms in sorted(grouped.items())
    }
    return HardData(
        hard_protocol_hash=hard_protocol_hash,
        parent_protocol_hash=parent_protocol_hash,
        scores=scores,
    )


def _load_hard(directory: Path) -> HardData:
    """The sole E1 touchpoint: an E1 ``hard/`` results dir -> :class:`HardData`.

    Loaded without ``expected_parent_hash`` so a foreign parent is labelled
    "differs" in the block rather than refused.
    """
    results = load_hard_results(directory)
    pairs = [
        (arm, item)
        for suite in results.suites()
        for arm in results.arms(suite)
        for item in results.files[(suite, arm)].items
    ]
    return hard_data_from_items(
        pairs,
        hard_protocol_hash=results.hard_protocol_hash,
        parent_protocol_hash=results.parent_protocol_hash,
    )


def _check_hard_arms(hard: HardData, p: BenchProtocol) -> None:
    arm_ids = {a.id for a in p.arms}
    for arm in sorted({arm for arms in hard.scores.values() for arm in arms}):
        if arm not in arm_ids:
            raise ValueError(f"hard arm {arm} is not one of the protocol arms")


@dataclass(frozen=True)
class ReportInputs:
    """Everything the renderers read; no renderer touches a file itself."""

    protocol: BenchProtocol
    decision: DecisionFile
    triage: TriageFile | None = None
    probes: Mapping[str, ProbeFacts] = field(default_factory=dict)
    launch_checks: tuple[LaunchCheckRow, ...] = ()
    appendices: Mapping[str, AppendixData] = field(default_factory=dict)
    hard: HardData | None = None

    @classmethod
    def load(  # noqa: PLR0913 - one keyword per CLI input file
        cls,
        *,
        bench_dir: Path,
        protocol: Path,
        decision: Path,
        triage: Path | None = None,
        probes: Path | None = None,
        launch_checks: Path | None = None,
        appendices: Mapping[str, Path] | None = None,
        hard: Path | None = None,
    ) -> ReportInputs:
        """Load every input file. Raises OSError / ValueError on bad inputs."""
        p = load_protocol(protocol)
        if p.stage == "secondary":
            raise ValueError(
                f"{protocol}: stage 'secondary' is not accepted as --protocol; "
                "secondary results only appear through --appendix"
            )
        decision_file = DecisionFile.model_validate_json(decision.read_text())
        triage_file = (
            None if triage is None else TriageFile.model_validate_json(triage.read_text())
        )
        probe_facts = None if probes is None else load_probe_facts(probes)
        if launch_checks is None:
            rows: list[LaunchCheckRow] = []
        else:
            rows = [
                LaunchCheckRow.model_validate_json(line)
                for line in launch_checks.read_text().splitlines()
                if line.strip()
            ]
        appendix_data = {
            name: _load_appendix(name, path, bench_dir)
            for name, path in (appendices or {}).items()
        }
        hard_data = None if hard is None else _load_hard(hard)
        if hard_data is not None:
            _check_hard_arms(hard_data, p)
        return cls(
            protocol=p,
            decision=decision_file,
            triage=triage_file,
            probes=probe_facts or {},
            launch_checks=tuple(rows),
            appendices=appendix_data,
            hard=hard_data,
        )


def _load_appendix(name: str, path: Path, bench_dir: Path) -> AppendixData:
    if not re.fullmatch(r"[a-z0-9_-]+", name):
        raise ValueError(f"appendix name {name!r} must match [a-z0-9_-]+")
    if path.is_dir():
        return DirAppendix(rows=_appendix_rows(path))
    return FileAppendix(source=_display_path(path, bench_dir), content=path.read_text())


def _display_path(path: Path, bench_dir: Path) -> str:
    """A bench-dir-relative (or cwd-relative) path; no local filesystem paths."""
    for base in (bench_dir, Path.cwd()):
        try:
            return path.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            continue
    raise ValueError(
        f"{path} is outside the bench dir {bench_dir} and the cwd; pass a relative path"
    )


def _appendix_rows(directory: Path) -> tuple[AppendixRow, ...]:
    """Numbers from a directory of result JSONs (e.g. the AW secondary run)."""
    coding: dict[str, tuple[float, str | None]] = {}
    agentworld: dict[str, tuple[float | None, tuple[float, float] | None, int, str | None]] = {}
    for file in sorted(directory.iterdir()):
        if not (file.name.startswith("result_") and file.name.endswith(".json")):
            continue
        data = json.loads(file.read_text())
        stamp = data.get("protocol") or {}
        arm = str(stamp.get("arm", "unknown"))
        stamp_hash = stamp.get("hash") if isinstance(stamp.get("hash"), str) else None
        if file.name.startswith("result_agentworld_"):
            scores = [float(r["score_0_100"]) for r in data["records"]]
            if scores:
                mean, lo, hi = mean_ci(scores)
                agentworld[arm] = (mean, (lo, hi), len(scores), stamp_hash)
            else:
                agentworld[arm] = (None, None, 0, stamp_hash)
        else:
            coding[arm] = (float(data["summary"]["stats"]["mean"]), stamp_hash)
    rows: list[AppendixRow] = []
    for arm in sorted(set(coding) | set(agentworld)):
        aw = agentworld.get(arm)
        co = coding.get(arm)
        stamped = aw[3] if aw is not None else (co[1] if co is not None else None)
        rows.append(
            AppendixRow(
                arm=arm,
                hash=stamped,
                aw_mean=None if aw is None else aw[0],
                aw_ci=None if aw is None else aw[1],
                aw_n=0 if aw is None else aw[2],
                coding_mean=None if co is None else co[0],
            )
        )
    return tuple(rows)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _cell(value: Any) -> str:
    text = _DASH if value is None else str(value)
    return text.replace("|", "\\|")


def _fmt(value: float | None, nd: int) -> str:
    return _DASH if value is None else f"{value:.{nd}f}"


def _fmt_ci(ci: tuple[float, float] | None, nd: int) -> str:
    if ci is None:
        return _DASH
    return f"[{_fmt(ci[0], nd)}, {_fmt(ci[1], nd)}]"


def _diff_cell(mean: float | None, ci: tuple[float, float] | None, nd: int) -> str:
    if mean is None and ci is None:
        return _DASH
    return f"{_fmt(mean, nd)} {_fmt_ci(ci, nd)}"


def _arm_order(p: BenchProtocol) -> list[str]:
    return [p.incumbent] + [a.id for a in p.arms if a.id != p.incumbent]


def _protocol_arm(p: BenchProtocol, arm_id: str) -> Any:
    for a in p.arms:
        if a.id == arm_id:
            return a
    raise ValueError(f"arm {arm_id!r} is not one of the protocol arms")


# ---------------------------------------------------------------------------
# Section renderers: each is (ReportInputs) -> markdown ending in a newline
# ---------------------------------------------------------------------------


def _render_title(inputs: ReportInputs) -> str:
    d = inputs.decision
    winner = f" ({d.winner})" if d.winner else ""
    return (
        f"# {inputs.protocol.name}\n\n"
        "Tables and charts live in REPORT.md; this README is the decision report. "
        f"**Answer: {d.verdict}{winner}** — see [Verdict](#verdict).\n"
    )


def _render_arms(inputs: ReportInputs) -> str:
    lines = [
        "Run in protocol arm order; the incumbent decides ties:",
        "",
        "| Arm | Engine | Sampler | Port | Class |",
        "|---|---|---|---:|---|",
    ]
    for arm in inputs.protocol.arms:
        spec = REGISTRY[arm.id]
        lines.append(
            f"| {_cell(arm.id)} | {arm.engine} | {arm.sampler} | {spec.port} | "
            f"{_cell(spec.architecture)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_rule(inputs: ReportInputs) -> str:
    dec = inputs.protocol.decision
    assert dec is not None  # stage 'secondary' is rejected at load
    lines = [
        f"Rule `{RULE}` — CI-based non-inferiority (coding Newcombe, AgentWorld paired "
        "t), Holm-adjusted across challengers; a challenger is adoptable iff both "
        "endpoints, safety and the speed caps hold.",
        "",
        f"- alpha {dec.alpha} (two-sided CI level 1-alpha; NI tests one-sided at alpha/2)",
        f"- power {dec.power}; aw_mde {dec.aw_mde}; aw_pilot_sd {dec.aw_pilot_sd}",
        f"- margins: coding_ni_margin {dec.coding_ni_margin}, aw_ni_margin {dec.aw_ni_margin}",
        f"- caps: tc_cap {dec.tc_cap}, ta_cap {dec.ta_cap}; ctx_floor {dec.ctx_floor}",
        f"- multiplicity: {dec.multiplicity}",
        "",
    ]
    return "\n".join(lines)


def _render_context(inputs: ReportInputs) -> str:
    if not inputs.probes:
        return "No probe rows provided (context per arm unavailable).\n"
    lines = [
        "Adopted probe row per arm (the max-ctx ladder probe):",
        "",
        "| Arm | Ctx | Status | Needles found | Safety policy | Facts |",
        "|---|---:|---|---|---|---|",
    ]
    for arm_id in _arm_order(inputs.protocol):
        arm = _protocol_arm(inputs.protocol, arm_id)
        row = inputs.probes.get(arm_id)
        policy = _safety_policy_text(arm.safety)
        if row is None:
            lines.append(
                f"| {_cell(arm_id)} | {_DASH} | {_DASH} | {_DASH} | {policy} | no adopted row |"
            )
            continue
        found = sorted(n.depth for n in (row.needles or []) if n.found)
        needles = "/".join(f"{d:.1f}" for d in found) if found else "none"
        lines.append(
            f"| {_cell(arm_id)} | {row.ctx} | {row.status} | {needles} | {policy} | "
            f"{_safety_facts(arm.safety, row)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _safety_policy_text(policy: Any) -> str:
    if policy.policy == "vram_floor":
        return f"vram_floor (min {policy.min_free_mib} MiB)"
    return (
        f"stress_probe (pinned <= {policy.max_pinned_host_mib} MiB, "
        f"memavail >= {policy.min_memavail_mib} MiB)"
    )


def _safety_facts(policy: Any, row: ProbeFacts) -> str:
    def _int(value: int | None) -> str:
        return _DASH if value is None else str(value)

    if policy.policy == "vram_floor":
        return f"vram_free_mb {_int(row.vram_free_mb)}"
    return (
        f"memavail_min_mb {_int(row.memavail_min_mb)}, "
        f"pinned_host_mib {_int(row.pinned_host_mib)}, "
        f"xid {_int(row.xid_events)}, oom {_int(row.oom_events)}, "
        f"hung {_int(row.hung_task_events)}"
    )


def _render_setup(inputs: ReportInputs) -> str:
    p = inputs.protocol
    lines = [
        f"- Protocol hash: `{protocol_hash(p)}`",
        f"- Grader: `{p.grader_version}` (protocol grader_version)",
        f"- Judge model: {p.agentworld.judge_model}",
    ]
    pins = [
        f"{arm.id}: {pin.repo}@{pin.revision} (files: {', '.join(pin.files)})"
        for arm in p.arms
        for pin in arm.models
    ]
    lines.append("- Model pins: " + ("; ".join(pins) if pins else "none (no HF pin)"))
    lines.append("")
    return "\n".join(lines)


def _render_method(inputs: ReportInputs) -> str:
    p = inputs.protocol
    coding = p.coding
    aw = p.agentworld
    lines = []
    if coding is not None:
        levels = ", ".join(f"L{n}" for n in coding.levels)
        lines.append(
            f"- Coding: {coding.iterations} iterations x {len(coding.levels)} levels "
            f"({levels}), max_tokens {coding.max_tokens}."
        )
    sampling = (
        f"fixed_temperature {aw.temperature}"
        if aw.sampling == "fixed_temperature"
        else "arm_sampler (arm recipe)"
    )
    n_plan = (
        f"{aw.sample_per_domain} per domain"
        if aw.sample_per_domain is not None
        else "full dataset"
    )
    domains = ", ".join(aw.domains) if aw.domains is not None else "all"
    lines.append(
        f"- AgentWorld: sampling {sampling}; n {n_plan}; domains {domains}; "
        f"gen_max_tokens {aw.gen_max_tokens}; gen_timeout_s {aw.gen_timeout_s:.1f}; "
        f"judge {aw.judge_model}."
    )
    lines.append("")
    return "\n".join(lines)


def _render_results(inputs: ReportInputs) -> str:
    d = inputs.decision
    lines = [
        "Challenger diff columns are challenger-minus-incumbent; CI level is 1-alpha "
        "of the protocol decision rule. Pass rate and its Wilson CI are 3 dp, AW and "
        "Tc/Ta are 2 dp.",
        "",
        "| Arm | Levels | Pass rate + 95% CI | Coding diff CI | AW mean + 95% CI |"
        " Paired n | AW diff + 95% CI | Tc s | Ta s | Truncated |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_id in _arm_order(inputs.protocol):
        arm = d.arms[arm_id]
        c = arm.coding
        aw = arm.aw
        lines.append(
            f"| {_cell(arm_id)} | {c.levels_passed}/{c.levels_total} | "
            f"{_fmt(c.pass_rate, 3)} {_fmt_ci(c.pass_rate_ci, 3)} | "
            f"{_fmt_ci(c.diff_ci, 3)} | "
            f"{_fmt(aw.mean, 2)} {_fmt_ci(aw.mean_ci, 2)} | "
            f"{aw.paired_n} | "
            f"{_diff_cell(aw.diff_mean, aw.diff_ci, 2)} | "
            f"{_fmt(arm.tc, 2)} | {_fmt(arm.ta, 2)} | {aw.n_truncated} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_failures(inputs: ReportInputs) -> str:
    triage = inputs.triage
    if triage is None:
        return NO_TRIAGE
    reasons = ", ".join(f"{k} {v}" for k, v in triage.counts_by_reason.items() if v)
    categories = ", ".join(f"{k} {v}" for k, v in triage.counts_by_category.items() if v)
    lines = [
        f"{len(triage.failures)} stored failures; "
        f"artefact candidates: {triage.artefact_candidates}.",
        "",
        f"Counts by reason: {reasons or 'none'}. Counts by category: {categories or 'none'}.",
        "",
        "| Model | Iter | Level | Category | Reasons | Artefact candidate |",
        "|---|---:|---:|---|---|---|",
    ]
    for f in triage.failures:
        reasons_txt = ", ".join(f.reasons) if f.reasons else _DASH
        lines.append(
            f"| {_cell(f.model_id)} | {f.iteration} | {f.level} | {f.category} | "
            f"{reasons_txt} | {'yes' if f.artefact_candidate else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_launch(inputs: ReportInputs) -> str:
    if not inputs.launch_checks:
        return "No launch-check rows recorded.\n"
    lines = [
        "R4 argv verification: every expected flag reached the engine process.",
        "",
        "| Arm | Unit | Engine | PID | OK | Missing |",
        "|---|---|---|---:|---|---|",
    ]
    for row in inputs.launch_checks:
        pid = str(row.pid) if row.pid is not None else "not found"
        missing = ", ".join(row.missing) if row.missing else _DASH
        lines.append(
            f"| {_cell(row.arm_id)} | {_cell(row.unit)} | {row.engine} | {pid} | "
            f"{'yes' if row.ok else 'no'} | {missing} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_override(inputs: ReportInputs) -> str:
    override = inputs.decision.protocol_override
    assert override is not None  # only rendered when present
    hashes = json.dumps(override.get("hashes", {}), sort_keys=True)
    return (
        "**protocol_override recorded:** a mixed-protocol merge was allowed on the "
        f"record. Reason: {override.get('reason')!r}. Hashes: `{hashes}`.\n"
    )


def _render_verdict(inputs: ReportInputs) -> str:
    d = inputs.decision
    winner = f" Winner: `{d.winner}`." if d.winner else ""
    lines = [f"**{d.verdict}.**{winner} Holm family size {d.holm.family_size}.", ""]
    for arm_id in _arm_order(inputs.protocol):
        arm = d.arms[arm_id]
        reasons = "; ".join(arm.reasons) if arm.reasons else "none"
        tag = " (incumbent)" if arm_id == d.incumbent else ""
        lines.append(
            f"- `{arm_id}`{tag}: adoptable {'yes' if arm.adoptable else 'no'} — {reasons}"
        )
    lines.append("")
    return "\n".join(lines)


def _render_dir_appendix(appendix: DirAppendix, inputs: ReportInputs) -> str:
    own_hash = protocol_hash(inputs.protocol)
    lines = [
        "Appendix results; each row carries the protocol hash stamped in its result "
        "files. A row whose hash differs from this run's protocol is **not deciding**.",
        "",
        "| Arm | AW mean + 95% CI | n | Coding mean | Stamped protocol | Deciding |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in sorted(appendix.rows, key=lambda r: r.arm):
        deciding = "deciding" if row.hash == own_hash else "not deciding"
        lines.append(
            f"| {_cell(row.arm)} | {_fmt(row.aw_mean, 2)} {_fmt_ci(row.aw_ci, 2)} | "
            f"{row.aw_n} | {_fmt(row.coding_mean, 2)} | {row.hash or 'legacy'} | "
            f"{deciding} |"
        )
    lines.append("")
    return "\n".join(lines)


def _hard_diff_cell(d: PairedDiff) -> str:
    """Paired diff + 95% CI; no CI for one pair (a zero-width CI would mislead)."""
    if d.n == 0:
        return _DASH
    if d.n == 1:
        return _diff_cell(d.mean, None, 3)
    return _diff_cell(d.mean, paired_ci(d, confidence=0.95), 3)


def _hard_missing(inc: Mapping[HardKey, float], ch: Mapping[HardKey, float]) -> str:
    """Unpaired keys of one challenger, both directions; "" when none."""
    not_in_inc = sorted("/".join(k) for k in ch if k not in inc)
    not_in_ch = sorted("/".join(k) for k in inc if k not in ch)
    parts = []
    if not_in_inc:
        parts.append(f"not in incumbent: {', '.join(not_in_inc)}")
    if not_in_ch:
        parts.append(f"not in challenger: {', '.join(not_in_ch)}")
    return "; ".join(parts)


def _render_hard(hard: HardData, inputs: ReportInputs) -> str:
    """The descriptive harder-suite block; never part of the decision rule."""
    p = inputs.protocol
    _check_hard_arms(hard, p)
    own_hash = protocol_hash(p)
    parent = (
        "matches this run's protocol"
        if hard.parent_protocol_hash == own_hash
        else f"differs from this run's protocol `{own_hash}`"
    )
    lines = [
        "Descriptive, not deciding: these numbers never enter the decision rule; the "
        "verdict above comes only from the deciding endpoints. Diff is "
        "challenger-minus-incumbent over paired keys only; CI is a 95% paired t "
        "interval; scores are 0-1, 3 dp.",
        "",
        f"- Hard protocol: `{hard.hard_protocol_hash}`",
        f"- Parent protocol: `{hard.parent_protocol_hash}` ({parent})",
        "",
        "| Suite | Arm | Mean | Items | Diff vs incumbent + 95% CI | Paired n | Missing keys |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    missing_lines: list[str] = []
    for suite in sorted(hard.scores):
        arms = hard.scores[suite]
        inc_scores = arms.get(p.incumbent, {})
        for arm_id in _arm_order(p):
            scores = arms.get(arm_id)
            if not scores:
                continue
            mean = sum(scores.values()) / len(scores)
            head = f"| {suite} | {_cell(arm_id)} | {_fmt(mean, 3)} | {len(scores)} |"
            if arm_id == p.incumbent:
                lines.append(f"{head} {_DASH} | {_DASH} | {_DASH} |")
                continue
            d = paired_diff(inc_scores, scores)
            lines.append(
                f"{head} {_hard_diff_cell(d)} | {d.n} | {d.missing_in_a + d.missing_in_b} |"
            )
            missing = _hard_missing(inc_scores, scores)
            if missing:
                missing_lines.append(f"- {suite}, `{arm_id}`: {missing}")
    lines.append("")
    if missing_lines:
        lines.extend(["Missing keys (listed, never imputed):", "", *missing_lines])
    else:
        lines.append("Missing keys: none.")
    lines.append("")
    return "\n".join(lines)


_GEN_RENDERERS: Mapping[str, Callable[[ReportInputs], str]] = {
    "title": _render_title,
    "arms": _render_arms,
    "rule": _render_rule,
    "context": _render_context,
    "setup": _render_setup,
    "method": _render_method,
    "results": _render_results,
    "failures": _render_failures,
    "launch": _render_launch,
    "verdict": _render_verdict,
}


def render(inputs: ReportInputs) -> dict[str, str]:
    """Gen-block name -> markdown body (every body ends in a newline)."""
    out = {name: fn(inputs) for name, fn in _GEN_RENDERERS.items()}
    if inputs.decision.protocol_override is not None:
        out["override"] = _render_override(inputs)
    for name, appendix in inputs.appendices.items():
        if isinstance(appendix, FileAppendix):
            out[f"appendix-{name}"] = f"{_VERBATIM_PREFIX}{appendix.source}\n{appendix.content}"
        else:
            out[f"appendix-{name}"] = _render_dir_appendix(appendix, inputs)
    if inputs.hard is not None:
        out[HARD_GEN] = _render_hard(inputs.hard, inputs)
    return out


# ---------------------------------------------------------------------------
# Merge + check
# ---------------------------------------------------------------------------


def _gen_block(name: str, body: str) -> str:
    if body.startswith(_VERBATIM_PREFIX):
        source, _, content = body[len(_VERBATIM_PREFIX) :].partition("\n")
        return f"<!-- gen:{name} source={source} -->\n{content}<!-- /gen:{name} -->"
    return f"<!-- gen:{name} -->\n{body}<!-- /gen:{name} -->"


def _prose_block(name: str, body: str) -> str:
    return f"<!-- prose:{name} -->\n{body}<!-- /prose:{name} -->"


def _validate_existing(existing: str, rendered: Mapping[str, str]) -> dict[str, str]:
    """Parse prose blocks out of an existing README; error on unknown blocks."""
    prose = {m["name"]: m["body"] for m in PROSE_RE.finditer(existing)}
    unknown = sorted(set(prose) - _PROSE_NAMES)
    if unknown:
        raise ValueError(f"unknown prose block(s) in existing README: {unknown}")
    unknown_gen = sorted({m["name"] for m in GEN_RE.finditer(existing)} - set(rendered))
    if unknown_gen:
        raise ValueError(f"unexpected gen block(s) in existing README: {unknown_gen}")
    spans = sorted(
        (m.start(), m.end()) for m in (*PROSE_RE.finditer(existing), *GEN_RE.finditer(existing))
    )
    pos = 0
    for start, end in spans:
        _reject_stray(existing[pos:start])
        pos = end
    _reject_stray(existing[pos:])
    return prose


def _reject_stray(gap: str) -> None:
    """Only headings and blank lines may live between blocks."""
    for line in gap.splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            raise ValueError("hand-written content outside gen/prose blocks; move it into one")


def write_readme(path: Path, rendered: Mapping[str, str], *, existing: str | None) -> str:
    """Compose the README (skeleton or merge) and write it; returns the text."""
    prose = {} if existing is None else _validate_existing(existing, rendered)
    parts: list[str] = []
    for section in SECTIONS:
        if section.name not in _NO_HEADING:
            parts.append(f"## {section.name}\n\n")
        if section.gen is not None and section.gen in rendered:
            parts.append(_gen_block(section.gen, rendered[section.gen]))
            parts.append("\n\n")
        if section.prose is not None:
            prose_body = prose.get(section.prose, _PROSE_PLACEHOLDER)
            parts.append(_prose_block(section.prose, prose_body))
            parts.append("\n\n")
    if HARD_GEN in rendered:
        parts.append(f"## {HARD_HEADING}\n\n")
        parts.append(_gen_block(HARD_GEN, rendered[HARD_GEN]))
        parts.append("\n\n")
    for name in sorted(k for k in rendered if k.startswith("appendix-")):
        parts.append(f"## Appendix {name.removeprefix('appendix-')}\n\n")
        parts.append(_gen_block(name, rendered[name]))
        parts.append("\n\n")
    text = "".join(parts).rstrip("\n") + "\n"
    path.write_text(text)
    return text


def check_readme(text: str, rendered: Mapping[str, str]) -> list[str]:
    """Every way the README on disk disagrees with a fresh render."""
    blocks = {m["name"]: m for m in GEN_RE.finditer(text)}
    errors = [
        *(f"missing gen block {n}" for n in sorted(set(rendered) - set(blocks))),
        *(f"unknown gen block {n}" for n in sorted(set(blocks) - set(rendered))),
    ]
    errors.extend(_stale_blocks(blocks, rendered))
    if rendered.get("failures") == NO_TRIAGE:
        errors.append("triage not run: run failure_triage before --check")
    errors.extend(_unbacked_numbers(text, blocks))
    return errors


def _stale_blocks(blocks: Mapping[str, re.Match[str]], rendered: Mapping[str, str]) -> list[str]:
    errors: list[str] = []
    for name in sorted(set(blocks) & set(rendered)):
        expected = rendered[name]
        expected_source = None
        if expected.startswith(_VERBATIM_PREFIX):
            expected_source, _, expected = expected[len(_VERBATIM_PREFIX) :].partition("\n")
        block = blocks[name]
        if block["source"] != expected_source or block["body"] != expected:
            errors.append(f"stale gen block {name}")
    return errors


def _unbacked_numbers(text: str, blocks: Mapping[str, re.Match[str]]) -> list[str]:
    bodies = {name: m["body"] for name, m in blocks.items()}
    all_gen = "".join(bodies.values())
    # a verbatim file appendix (marker carries source=) must be backed by
    # non-appendix gen blocks; generated dir-appendix tables back themselves
    deciding_gen = "".join(body for name, body in bodies.items() if blocks[name]["source"] is None)
    errors = [
        f"unbacked {num} in prose {match['name']}"
        for match in PROSE_RE.finditer(text)
        for num in sorted(prose_numbers(match["body"]))
        if not backed(num, all_gen)
    ]
    errors.extend(
        f"unbacked {num} in appendix file {name}"
        for name, body in bodies.items()
        if blocks[name]["source"] is not None
        for num in sorted(prose_numbers(body))
        if not backed(num, deciding_gen)
    )
    return errors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m gpumod.benchmarks.dedicated_report",
        description="Render the README decision report and gate it with --check.",
    )
    p.add_argument("--bench-dir", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--decision", type=Path, required=True)
    p.add_argument("--triage", type=Path, default=None)
    p.add_argument("--probes", type=Path, default=None)
    p.add_argument("--launch-checks", type=Path, default=None)
    p.add_argument(
        "--appendix",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="extra gen block; PATH may be a result-JSON directory or a file",
    )
    p.add_argument(
        "--hard",
        type=Path,
        default=None,
        metavar="DIR",
        help="harder-suite results dir (E1 layout); adds a descriptive gen:hard block",
    )
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--write", type=Path, default=None)
    out.add_argument("--check", type=Path, default=None)
    return p


def _appendix_args(specs: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for spec in specs:
        name, sep, value = spec.partition("=")
        if not sep or not value:
            raise ValueError(f"--appendix expects NAME=PATH, got {spec!r}")
        out[name] = Path(value)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        inputs = ReportInputs.load(
            bench_dir=args.bench_dir,
            protocol=args.protocol,
            decision=args.decision,
            triage=args.triage,
            probes=args.probes,
            launch_checks=args.launch_checks,
            appendices=_appendix_args(args.appendix),
            hard=args.hard,
        )
        rendered = render(inputs)
        if args.write is not None:
            existing = args.write.read_text() if args.write.exists() else None
            write_readme(args.write, rendered, existing=existing)
            sys.stdout.write(f"wrote {args.write}\n")
            return 0
        assert args.check is not None
        text = args.check.read_text()
    except (OSError, ValueError) as exc:  # ValueError incl. pydantic ValidationError
        sys.stderr.write(f"error: {exc}\n")
        return 2
    errors = check_readme(text, rendered)
    if errors:
        sys.stderr.write("CHECK FAILED:\n  " + "\n  ".join(errors) + "\n")
        return 1
    sys.stdout.write(f"OK {args.check} matches the current render\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
