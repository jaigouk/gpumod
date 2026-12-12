"""Hard-suite harness: freeze item sets, drive ``run_item``, write E1 results (gpumod-t7rl).

Run from the repo root as ``python -m gpumod.benchmarks.hard.harness <cmd>``:

* ``items``      build and freeze a suite A or suite C item set (JSON + its hash);
* ``pin``        replace the suite C placeholder hash in a hard protocol, once;
* ``verify``     check a hard protocol against its parent, an item set, results;
* ``run``        run one (suite, arm) against a live llama-server;
* ``summarize``  render the pilot summary (``pilot.py``), or ``--check`` it.

Every command returns 0 ok, 1 aborted / check failed, 2 input error, and its
last stdout line is a one-line verdict.

Failure split (E1): a model failure is a record with ``error`` set; an
infrastructure failure (:data:`INFRA_ERRORS`) writes no record and one runlog
row; nothing is imputed. ``MAX_CONSECUTIVE_INFRA`` connection-class errors in a
row abort the (suite, arm).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeVar, cast

import httpx

from gpumod.benchmarks.coding.llm_client import LlamaCppClient
from gpumod.benchmarks.hard import pilot
from gpumod.benchmarks.hard.protocol import (
    HardSuiteProtocol,
    HardSuiteSpec,
    hard_protocol_hash,
    item_set_sha256,
    load_hard_protocol,
    suite_spec,
    verify_parent,
)
from gpumod.benchmarks.hard.results import (
    HARD_SUBDIR,
    HardItemResult,
    HardStamp,
    hard_stamp,
    load_hard_results,
    result_filename,
    write_hard_results,
)
from gpumod.benchmarks.hard.suite_a import paired_key_for
from gpumod.benchmarks.hard.suite_a import run_item as run_item_a
from gpumod.benchmarks.hard.suite_a.family import (
    SuiteAItem,
    TaskFamily,
    build_items,
    item_sha256,
)
from gpumod.benchmarks.hard.suite_c import (
    CharRatioCounter,
    OracleError,
    ServerTokenCounter,
    SuiteCError,
    SuiteCItem,
    TokenCounter,
    build_item_set_per_tier,
    item_spec,
    seeds_per_tier,
    tier_fits,
    tier_tokens,
)
from gpumod.benchmarks.hard.suite_c import run_item as run_item_c
from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.benchmarks.protocol import load_protocol
from gpumod.benchmarks.stats import paired_diff

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from gpumod.benchmarks.hard.suite_a.sandbox import HiddenTestRunner

DEFAULT_TIMEOUT_S: Final = 900.0
MIN_TIMEOUT_S: Final = 600.0  # 128K prefill + 8192 decode; 200K later
TRANSPORT_MARGIN_S: Final = (
    60.0  # client timeout = spec.timeout_s + margin: per-call cap fires first
)
MAX_CONSECUTIVE_INFRA: Final = 3  # consecutive connection-class errors -> abort the (suite, arm)
PLACEHOLDER_SHA: Final = "sha256:" + "0" * 64
MESSAGE_CAP: Final = 300

# Connection-class: counted towards MAX_CONSECUTIVE_INFRA. httpx.TransportError
# covers a server that dies mid-response (RemoteProtocolError / ReadError), which
# LlamaCppClient does not translate into ConnectionError.
CONNECTION_ERRORS: Final[tuple[type[BaseException], ...]] = (ConnectionError, httpx.TransportError)
INFRA_ERRORS: Final[tuple[type[BaseException], ...]] = (
    *CONNECTION_ERRORS,
    json.JSONDecodeError,  # 5xx with a non-JSON body
    OracleError,
    SuiteCError,  # ItemDriftError, TokenCountError, ...
)

SuiteAC = Literal["A", "C"]
ItemStatus = Literal["written", "infra_error", "not_run"]
T = TypeVar("T")

_SHA_RE: Final = re.compile(r"^sha256:[0-9a-f]{64}$")


class HarnessError(Exception):
    """Input or consistency error (CLI rc 2)."""


@dataclass(frozen=True)
class ItemLogRow:
    key: tuple[str, ...]
    status: ItemStatus
    error_type: str | None
    message: str | None


@dataclass(frozen=True)
class RunReport:
    written: int
    infra_errors: int
    not_run: int
    aborted: bool


class HarnessAbort(Exception):  # noqa: N818 (name fixed by the ticket interface)
    """Too many consecutive infrastructure errors (CLI rc 1)."""

    def __init__(self, message: str, report: RunReport) -> None:
        super().__init__(message)
        self.report = report


class HarnessClient(Protocol):
    """What the harness needs from a client (``LlamaCppClient`` and the test fakes)."""

    async def generate(self, prompt: str, **kwargs: Any) -> str: ...

    async def count_tokens(self, text: str) -> int | None: ...

    async def close(self) -> None: ...


# --------------------------------------------------------------------------- items


def build_suite_a_items(
    family_ids: Sequence[str],
    *,
    seed: int,
    per_family: int,
    families: Mapping[str, TaskFamily] | None = None,
) -> list[SuiteAItem]:
    """Round-robin order (v0 of every family, then v1, ...): a budget stop stays balanced."""
    if per_family < 1:
        raise HarnessError(f"per_family must be >= 1, got {per_family}")
    per = {f: build_items(f, seed=seed, count=per_family, families=families) for f in family_ids}
    return [per[f][v] for v in range(per_family) for f in family_ids]


def suite_a_spec(item: SuiteAItem) -> dict[str, str | int]:
    return {
        "family": item.family_id,
        "variant": item.variant,
        "seed": item.seed,
        "item_sha256": item_sha256(item),
    }


def materialize_suite_a(
    specs: Sequence[Mapping[str, Any]], *, families: Mapping[str, TaskFamily] | None = None
) -> list[SuiteAItem]:
    """Regenerate the items of ``specs`` (in order); HarnessError on any content drift."""
    need: dict[tuple[str, int], int] = {}
    for s in specs:
        k = (str(s["family"]), int(s["seed"]))
        need[k] = max(need.get(k, 0), int(s["variant"]) + 1)
    built: dict[tuple[str, int], tuple[SuiteAItem, ...]] = {}
    try:
        for (fam, seed), count in need.items():
            built[(fam, seed)] = build_items(fam, seed=seed, count=count, families=families)
    except ValueError as e:
        raise HarnessError(str(e)) from e
    items: list[SuiteAItem] = []
    for s in specs:
        item = built[(str(s["family"]), int(s["seed"]))][int(s["variant"])]
        if item_sha256(item) != s["item_sha256"]:
            raise HarnessError(
                f"suite A item drift: {s['family']} v{s['variant']} seed {s['seed']} "
                f"regenerates to {item_sha256(item)}, frozen {s['item_sha256']}"
            )
        items.append(item)
    return items


async def build_suite_c_items(
    tiers: Sequence[str], per_tier: int, *, first_seed: int, counter: TokenCounter
) -> list[SuiteCItem]:
    """Disjoint seeds per tier (``seeds_per_tier``), sized, then tiers interleaved."""
    plan = seeds_per_tier(tiers, per_tier, first_seed=first_seed)
    items = await build_item_set_per_tier(plan, counter)
    by_tier = {t: [i for i in items if i.tier == t] for t in tiers}
    return [by_tier[t][k] for k in range(per_tier) for t in tiers]


def write_item_set(path: Path, suite: SuiteAC, specs: Sequence[Mapping[str, Any]]) -> str:
    """Write ``{"suite", "item_set_sha256", "items"}`` (stable JSON); return the hash."""
    sha = item_set_sha256(specs)
    data = {"suite": suite, "item_set_sha256": sha, "items": [dict(s) for s in specs]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return sha


def load_item_set(path: Path) -> tuple[SuiteAC, list[dict[str, Any]]]:
    """Read an item set; HarnessError if its stored hash does not match its content."""
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise HarnessError(f"cannot read item set {path}: {e}") from e
    suite = data.get("suite")
    if suite not in ("A", "C"):
        raise HarnessError(f"{path}: suite must be A or C, got {suite!r}")
    items = data.get("items")
    if not isinstance(items, list):
        raise HarnessError(f"{path}: items must be a list")
    actual = item_set_sha256(items)
    if actual != data.get("item_set_sha256"):
        raise HarnessError(
            f"{path}: stored item_set_sha256 {data.get('item_set_sha256')} != content {actual}"
        )
    return cast("SuiteAC", suite), items


def _check_rows(spec: HardSuiteSpec, suite: SuiteAC, specs: Sequence[Mapping[str, Any]]) -> None:
    """Seeds (and suite C tiers) of ``specs`` against the protocol spec."""
    if not specs:
        raise HarnessError(f"suite {suite}: empty item set")
    seed_field = "seed" if suite == "A" else "haystack_seed"
    seeds = {int(s[seed_field]) for s in specs}
    if seeds != set(spec.seeds):
        raise HarnessError(
            f"suite {suite}: item seeds {sorted(seeds)} != protocol seeds {sorted(spec.seeds)}"
        )
    if suite == "C":
        try:
            tiers = {tier_tokens(str(s["tier"])) for s in specs}
        except ValueError as e:
            raise HarnessError(str(e)) from e
        extra = sorted(tiers - set(spec.ctx_tiers))
        if extra:
            raise HarnessError(
                f"suite C: item tiers {extra} not in ctx_tiers {list(spec.ctx_tiers)}"
            )


def _spec(p: HardSuiteProtocol, suite: SuiteAC) -> HardSuiteSpec:
    try:
        return suite_spec(p, suite)
    except ValueError as e:
        raise HarnessError(str(e)) from e


def verify_item_set(
    p: HardSuiteProtocol, suite: SuiteAC, specs: Sequence[Mapping[str, Any]]
) -> None:
    """Hash (never the placeholder), seeds and tiers; HarnessError on any mismatch."""
    spec = _spec(p, suite)
    if spec.item_set_sha256 == PLACEHOLDER_SHA:
        raise HarnessError(f"suite {suite} item_set_sha256 is the placeholder: run `pin` first")
    actual = item_set_sha256(specs)
    if actual != spec.item_set_sha256:
        raise HarnessError(
            f"suite {suite}: item_set_sha256 {actual} != protocol {spec.item_set_sha256}"
        )
    _check_rows(spec, suite, specs)


_ID_LINE: Final = re.compile(r"^\s*(?:-\s+)?id:\s*['\"]?([ABC])['\"]?\s*(?:#.*)?$")
_HASH_LINE: Final = re.compile(r"^(\s*(?:-\s+)?item_set_sha256:\s*)(\S+)(\s*(?:#.*)?)$")
_ITEM_START: Final = re.compile(r"^(\s*)-\s")


def _suite_of_hash_line(lines: Sequence[str], idx: int) -> str | None:
    """The suite id of the list entry (under ``suites:``) holding hash line ``idx``."""
    key_col = len(lines[idx]) - len(lines[idx].lstrip(" -"))
    start = idx
    while start >= 0:
        m = _ITEM_START.match(lines[start])
        if m and len(m.group(1)) < key_col:
            break
        start -= 1
    if start < 0:
        return None
    head = _ITEM_START.match(lines[start])
    assert head is not None
    dash_col = len(head.group(1))
    end = start + 1
    while end < len(lines):
        line = lines[end]
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            indent = len(line) - len(line.lstrip(" "))
            if indent < dash_col or (indent == dash_col and not line.lstrip().startswith("-")):
                break
            m = _ITEM_START.match(line)
            if m and len(m.group(1)) == dash_col:
                break
        end += 1
    for line in lines[start:end]:
        m = _ID_LINE.match(line)
        if m:
            return m.group(1)
    return None


def pin_item_hash(hard_protocol_path: Path, suite: SuiteAC, sha: str) -> None:
    """Replace exactly ``suite``'s ``item_set_sha256`` line, once, if it is the placeholder.

    A text edit (comments and layout survive). The result is re-parsed and must
    equal the original protocol with only that hash changed; otherwise nothing
    is written.
    """
    if not _SHA_RE.fullmatch(sha) or sha == PLACEHOLDER_SHA:
        raise HarnessError(f"not a pinnable sha256: {sha!r}")
    before = load_hard_protocol(hard_protocol_path)
    current = _spec(before, suite).item_set_sha256
    if current != PLACEHOLDER_SHA:
        raise HarnessError(f"suite {suite} item_set_sha256 is {current}, not the placeholder")
    text = hard_protocol_path.read_text()
    lines = text.split("\n")
    targets = [
        i
        for i, line in enumerate(lines)
        if _HASH_LINE.match(line) and _suite_of_hash_line(lines, i) == suite
    ]
    if len(targets) != 1:
        raise HarnessError(
            f"expected one suite {suite} item_set_sha256 line, found {len(targets)}"
        )
    m = _HASH_LINE.match(lines[targets[0]])
    assert m is not None
    if m.group(2).strip("'\"") != PLACEHOLDER_SHA:
        raise HarnessError(
            f"suite {suite} hash line is not the placeholder: {lines[targets[0]]!r}"
        )
    lines[targets[0]] = f"{m.group(1)}{sha}{m.group(3)}"
    new_text = "\n".join(lines)
    tmp = hard_protocol_path.with_name(hard_protocol_path.name + ".tmp")
    tmp.write_text(new_text)
    try:
        after = load_hard_protocol(tmp)
    except Exception as e:
        tmp.unlink()
        raise HarnessError(f"pinned protocol does not parse: {e}") from e
    expected = before.model_copy(
        update={
            "suites": tuple(
                s.model_copy(update={"item_set_sha256": sha}) if s.id == suite else s
                for s in before.suites
            )
        }
    )
    if after != expected:
        tmp.unlink()
        raise HarnessError("pin would change more than the suite hash; nothing written")
    tmp.replace(hard_protocol_path)


# --------------------------------------------------------------------------- client / arm


def make_client(base_url: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> LlamaCppClient:
    if timeout_s < MIN_TIMEOUT_S:
        raise ValueError(f"client timeout {timeout_s} s is below the {MIN_TIMEOUT_S:.0f} s floor")
    return LlamaCppClient(base_url, timeout=timeout_s)


def default_base_url(arm_id: str) -> str:
    return f"http://127.0.0.1:{REGISTRY[arm_id].port}"


def sampler_kwargs(arm_id: str) -> dict[str, Any]:
    return REGISTRY[arm_id].sampler.to_dict()


def fitting_items(items: Sequence[SuiteCItem], ctx_size: int, max_tokens: int) -> list[SuiteCItem]:
    return [i for i in items if tier_fits(i.tier, ctx_size, max_tokens)]


# --------------------------------------------------------------------------- run loop


def scrub(message: str) -> str:
    """``$HOME`` -> ``~``, capped at :data:`MESSAGE_CAP` characters."""
    home = str(Path.home())
    if home and home != "/":
        message = message.replace(home, "~")
    return message[:MESSAGE_CAP]


async def run_suite(  # noqa: PLR0913 (interface fixed by the ticket)
    items: Sequence[T],
    *,
    key_of: Callable[[T], tuple[str, ...]],
    run_one: Callable[[T], Awaitable[HardItemResult]],
    existing: Mapping[tuple[str, ...], HardItemResult],
    checkpoint: Callable[[Sequence[HardItemResult]], None],
    log: Callable[[ItemLogRow], None],
    max_wall_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> RunReport:
    """Run every item not in ``existing``; checkpoint after each record (see module doc)."""
    records: list[HardItemResult] = list(existing.values())
    written = infra = not_run = streak = 0
    start = clock()
    todo = [i for i in items if key_of(i) not in existing]

    def flush() -> None:
        if records:
            checkpoint(list(records))

    for pos, item in enumerate(todo):
        key = key_of(item)
        if max_wall_s is not None and clock() - start >= max_wall_s:
            for rest in todo[pos:]:
                log(ItemLogRow(key_of(rest), "not_run", None, "wall budget reached"))
                not_run += 1
            break
        try:
            result = await run_one(item)
        except INFRA_ERRORS as e:
            infra += 1
            log(ItemLogRow(key, "infra_error", type(e).__name__, scrub(str(e))))
            streak = streak + 1 if isinstance(e, CONNECTION_ERRORS) else 0
            if streak >= MAX_CONSECUTIVE_INFRA:
                flush()
                report = RunReport(written, infra, not_run, aborted=True)
                raise HarnessAbort(
                    f"{streak} consecutive connection errors; last: {scrub(str(e))}", report
                ) from e
            continue
        except BaseException:
            flush()
            raise
        streak = 0
        records.append(result)
        written += 1
        checkpoint(list(records))
        log(ItemLogRow(key, "written", None, scrub(result.error) if result.error else None))
    return RunReport(written, infra, not_run, aborted=False)


# --------------------------------------------------------------------------- CLI


def _say(line: str) -> None:
    sys.stdout.write(line + "\n")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m gpumod.benchmarks.hard.harness",
        description="Hard-suite harness (gpumod-t7rl): items, pin, verify, run, summarize.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    it = sub.add_parser("items", help="build and freeze an item set")
    it.add_argument("--suite", choices=("A", "C"), required=True)
    it.add_argument("--families", help="A: comma-separated family ids")
    it.add_argument("--per-family", type=int, help="A: variants per family")
    it.add_argument("--seed", type=int, help="A: seed")
    it.add_argument("--tiers", help="C: comma-separated tiers, e.g. 64k,128k")
    it.add_argument("--per-tier", type=int, help="C: items per tier")
    it.add_argument("--first-seed", type=int, help="C: first haystack seed")
    it.add_argument("--counter", choices=("char-ratio", "server"), help="C: token counter")
    it.add_argument("--base-url", help="C --counter server: llama-server base URL")
    it.add_argument("--out", type=Path, required=True)

    pn = sub.add_parser("pin", help="pin a placeholder item_set_sha256 once")
    pn.add_argument("--hard-protocol", type=Path, required=True)
    pn.add_argument("--suite", choices=("A", "C"), required=True)
    pn.add_argument("--items", type=Path, required=True)

    vf = sub.add_parser("verify", help="check protocols, an item set and/or results")
    vf.add_argument("--hard-protocol", type=Path, required=True)
    vf.add_argument("--parent", type=Path, required=True)
    vf.add_argument("--suite", choices=("A", "C"))
    vf.add_argument("--items", type=Path)
    vf.add_argument("--regenerate", action="store_true", help="A: rebuild from the families")
    vf.add_argument("--results", type=Path, help="a hard/ results dir")
    vf.add_argument("--min-paired", type=int, default=1)
    vf.add_argument("--incumbent")
    vf.add_argument("--challenger")

    rn = sub.add_parser("run", help="run one (suite, arm) against a live server")
    rn.add_argument("--hard-protocol", type=Path, required=True)
    rn.add_argument("--parent", type=Path, required=True)
    rn.add_argument("--arm", required=True)
    rn.add_argument("--suite", choices=("A", "C"), required=True)
    rn.add_argument("--items", type=Path, required=True)
    rn.add_argument("--bench-dir", type=Path, required=True)
    rn.add_argument("--base-url")
    rn.add_argument("--timeout", type=float, help="may only raise the spec timeout_s")
    rn.add_argument("--ctx-size", type=int, help="C: the arm's served context")
    rn.add_argument("--max-wall-min", type=float)
    rn.add_argument("--resume", action="store_true")

    sm = sub.add_parser("summarize", help="pilot summary (summary.json + summary.md)")
    sm.add_argument("--hard", type=Path, required=True)
    sm.add_argument("--incumbent", required=True)
    sm.add_argument("--challenger", required=True)
    sm.add_argument("--out", type=Path, required=True)
    sm.add_argument("--check", action="store_true", help="recompute and compare; never write")
    return ap


def _load_pair(hard: Path, parent: Path) -> HardSuiteProtocol:
    p = load_hard_protocol(hard)
    verify_parent(p, load_protocol(parent))
    return p


def _cmd_items(
    args: argparse.Namespace, client_factory: Callable[[str, float], HarnessClient]
) -> int:
    if args.out.exists():
        raise HarnessError(f"{args.out} exists; an item set is frozen once")
    if args.suite == "A":
        if not args.families or args.per_family is None or args.seed is None:
            raise HarnessError("items --suite A needs --families, --per-family and --seed")
        fams = [f.strip() for f in args.families.split(",") if f.strip()]
        try:
            items_a = build_suite_a_items(fams, seed=args.seed, per_family=args.per_family)
        except ValueError as e:
            raise HarnessError(str(e)) from e
        sha = write_item_set(args.out, "A", [suite_a_spec(i) for i in items_a])
    else:
        if not args.tiers or args.per_tier is None or args.first_seed is None or not args.counter:
            raise HarnessError(
                "items --suite C needs --tiers, --per-tier, --first-seed, --counter"
            )
        tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
        if args.counter == "char-ratio":
            items_c = asyncio.run(
                build_suite_c_items(
                    tiers, args.per_tier, first_seed=args.first_seed, counter=CharRatioCounter()
                )
            )
        else:
            if not args.base_url:
                raise HarnessError("--counter server needs --base-url")
            items_c = asyncio.run(_size_with_server(args, tiers, client_factory))
        sha = write_item_set(args.out, "C", [item_spec(i) for i in items_c])
    _say(f"item_set_sha256 {sha}")
    return 0


async def _size_with_server(
    args: argparse.Namespace,
    tiers: Sequence[str],
    client_factory: Callable[[str, float], HarnessClient],
) -> list[SuiteCItem]:
    client = client_factory(args.base_url, DEFAULT_TIMEOUT_S)
    try:
        return await build_suite_c_items(
            tiers, args.per_tier, first_seed=args.first_seed, counter=ServerTokenCounter(client)
        )
    finally:
        await client.close()


def _cmd_pin(args: argparse.Namespace) -> int:
    suite, specs = load_item_set(args.items)
    if suite != args.suite:
        raise HarnessError(f"{args.items} is a suite {suite} item set, not {args.suite}")
    p = load_hard_protocol(args.hard_protocol)
    _check_rows(_spec(p, suite), suite, specs)
    sha = item_set_sha256(specs)
    pin_item_hash(args.hard_protocol, suite, sha)
    _say(f"pinned {suite} {sha}")
    return 0


def _regenerate_a(specs: Sequence[Mapping[str, Any]]) -> list[dict[str, str | int]]:
    fams = list(dict.fromkeys(str(s["family"]) for s in specs))
    seeds = {int(s["seed"]) for s in specs}
    counts = {f: sum(1 for s in specs if s["family"] == f) for f in fams}
    if len(seeds) != 1 or len(set(counts.values())) != 1:
        raise HarnessError(f"--regenerate needs one seed and equal counts: {seeds}, {counts}")
    try:
        items = build_suite_a_items(fams, seed=seeds.pop(), per_family=next(iter(counts.values())))
    except ValueError as e:
        raise HarnessError(str(e)) from e
    return [suite_a_spec(i) for i in items]


def _verify_results(args: argparse.Namespace, p: HardSuiteProtocol) -> list[str]:
    """Failures of the ``--results`` check (empty = ok)."""
    if not args.incumbent or not args.challenger:
        raise HarnessError("--results needs --incumbent and --challenger")
    try:
        res = load_hard_results(
            args.results,
            expected_hard_hash=hard_protocol_hash(p),
            expected_parent_hash=p.parent_protocol_hash,
        )
    except ValueError as e:
        return [str(e)]
    failures: list[str] = []
    for s in p.suites:
        missing = [a for a in (args.incumbent, args.challenger) if (s.id, a) not in res.files]
        if missing:
            failures.append(f"suite {s.id}: no results for {missing}")
            continue
        d = paired_diff(res.scores(s.id, args.incumbent), res.scores(s.id, args.challenger))
        line = f"suite {s.id}: paired {d.n} (missing {d.missing_in_a + d.missing_in_b})"
        _say(line)
        if d.n < args.min_paired:
            failures.append(f"{line} < min {args.min_paired}")
    return failures


def _cmd_verify(args: argparse.Namespace) -> int:
    p = _load_pair(args.hard_protocol, args.parent)
    if args.items is not None:
        suite, specs = load_item_set(args.items)
        if args.suite is not None and suite != args.suite:
            raise HarnessError(f"{args.items} is a suite {suite} item set, not {args.suite}")
        verify_item_set(p, suite, specs)
        if args.regenerate:
            if suite != "A":
                raise HarnessError("--regenerate is suite A only (suite C is sized live)")
            regenerated = _regenerate_a(specs)
            if regenerated != list(specs):
                raise HarnessError(
                    "suite A item set does not regenerate from the registered families"
                )
        _say(f"items ok suite {suite} n={len(specs)} {item_set_sha256(specs)}")
    if args.results is not None:
        failures = _verify_results(args, p)
        if failures:
            for f in failures:
                _say(f"FAIL {f}")
            _say("verify FAILED")
            return 1
    _say("verify ok")
    return 0


def _runlog_writer(path: Path) -> Callable[[ItemLogRow], None]:
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(row: ItemLogRow) -> None:
        rec = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "key": list(row.key),
            "status": row.status,
            "error_type": row.error_type,
            "message": row.message,
        }
        with path.open("a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    return write


@dataclass(frozen=True)
class _RunPlan:
    """A verified ``run`` invocation: everything decided before the first request."""

    arm: str
    suite: SuiteAC
    spec: HardSuiteSpec
    timeout_s: float
    stamp: HardStamp
    hard_dir: Path
    target: Path
    items: Sequence[Any]
    key_of: Callable[[Any], tuple[str, ...]]
    existing: Mapping[tuple[str, ...], HardItemResult]


def _effective_timeout(spec: HardSuiteSpec, override: float | None) -> float:
    if override is None:
        return spec.timeout_s
    if override < spec.timeout_s:
        raise HarnessError(f"--timeout {override} is below the spec {spec.timeout_s}")
    return override


def _existing(hard_dir: Path, stamp: HardStamp) -> dict[tuple[str, ...], HardItemResult]:
    """Records of ``stamp``'s (suite, arm); HarnessError if hard/ holds another protocol."""
    if not hard_dir.is_dir() or not any(hard_dir.glob("hard_*_*.json")):
        return {}
    try:
        res = load_hard_results(
            hard_dir,
            expected_hard_hash=stamp.hash,
            expected_parent_hash=stamp.parent_protocol_hash,
        )
    except ValueError as e:
        raise HarnessError(f"{hard_dir}: {e}") from e
    f = res.files.get((stamp.suite, stamp.arm))
    return {i.key: i for i in f.items} if f is not None else {}


def _plan_run(args: argparse.Namespace) -> _RunPlan:
    p = _load_pair(args.hard_protocol, args.parent)
    if args.arm not in p.arms:
        raise HarnessError(f"arm {args.arm!r} is not one of the hard protocol arms {list(p.arms)}")
    suite = cast("SuiteAC", args.suite)
    spec = _spec(p, suite)
    file_suite, specs = load_item_set(args.items)
    if file_suite != suite:
        raise HarnessError(f"{args.items} is a suite {file_suite} item set, not {suite}")
    verify_item_set(p, suite, specs)
    if suite == "C" and args.ctx_size is None:
        raise HarnessError("run --suite C needs --ctx-size (the arm's served context)")
    timeout_s = _effective_timeout(spec, args.timeout)
    stamp = hard_stamp(p, args.hard_protocol, args.arm, suite)
    hard_dir = args.bench_dir / HARD_SUBDIR
    target = hard_dir / result_filename(suite, args.arm)
    if target.exists() and not args.resume:
        raise HarnessError(f"{target} exists; pass --resume to continue it")
    existing = _existing(hard_dir, stamp)
    if suite == "A":
        return _RunPlan(
            args.arm, suite, spec, timeout_s, stamp, hard_dir, target,
            materialize_suite_a(specs), paired_key_for, existing,
        )  # fmt: skip
    all_c = [SuiteCItem.model_validate(s) for s in specs]
    items_c = fitting_items(all_c, args.ctx_size, spec.max_tokens)
    for tier in sorted({i.tier for i in all_c} - {i.tier for i in items_c}):
        _say(f"tier not run: {tier} (ctx {args.ctx_size} < tier + max_tokens {spec.max_tokens})")
    return _RunPlan(
        args.arm, suite, spec, timeout_s, stamp, hard_dir, target, items_c, _key_c, existing
    )


def _cmd_run(
    args: argparse.Namespace,
    client_factory: Callable[[str, float], HarnessClient],
    sandbox: HiddenTestRunner | None,
) -> int:
    plan = _plan_run(args)
    client = client_factory(
        args.base_url or default_base_url(plan.arm), plan.timeout_s + TRANSPORT_MARGIN_S
    )
    sampler = sampler_kwargs(plan.arm)
    spec = plan.spec

    async def run_one(item: Any) -> HardItemResult:
        if plan.suite == "A":
            return await run_item_a(
                client,
                item,
                sampler={**sampler, "max_tokens": spec.max_tokens},
                sandbox=sandbox,
                normalizer=REGISTRY[plan.arm].normalizer,
                artifact_dir=plan.hard_dir / "artifacts" / plan.arm,
            )
        return await run_item_c(
            client, item, max_tokens=spec.max_tokens, gen_kwargs=sampler, timeout_s=plan.timeout_s
        )

    def checkpoint(records: Sequence[HardItemResult]) -> None:
        write_hard_results(plan.hard_dir, plan.stamp, records, overwrite=True)

    async def go() -> RunReport:
        try:
            return await run_suite(
                plan.items,
                key_of=plan.key_of,
                run_one=run_one,
                existing=plan.existing,
                checkpoint=checkpoint,
                log=_runlog_writer(plan.hard_dir / f"runlog_{plan.suite}_{plan.arm}.jsonl"),
                max_wall_s=args.max_wall_min * 60 if args.max_wall_min is not None else None,
            )
        finally:
            await client.close()

    try:
        report = asyncio.run(go())
    except HarnessAbort as e:
        _say(f"ABORT {scrub(str(e))}")
        _say(f"aborted {plan.target} {_counts(e.report)}")
        return 1
    _say(f"wrote {plan.target} {_counts(report)}")
    return 0


def _counts(r: RunReport) -> str:
    return f"written={r.written} infra_error={r.infra_errors} not_run={r.not_run}"


def _key_c(item: SuiteCItem) -> tuple[str, ...]:
    return (str(item.haystack_seed), item.tier)


def _cmd_summarize(args: argparse.Namespace) -> int:
    s = pilot.summarize(args.hard, incumbent=args.incumbent, challenger=args.challenger)
    rendered = {"summary.json": pilot.to_json(s), "summary.md": pilot.render_markdown(s)}
    by = {x.suite: x.diff_sd for x in s.suites}
    verdict = f"B={s.b_decision} sd_A={_fmt(by.get('A'))} sd_C={_fmt(by.get('C'))}"
    if args.check:
        drift = [
            name
            for name, text in rendered.items()
            if not (args.out / name).is_file() or (args.out / name).read_text() != text
        ]
        if drift:
            _say(f"summary DRIFT {' '.join(drift)} {verdict}")
            return 1
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, text in rendered.items():
            (args.out / name).write_text(text)
    _say(f"summary ok {verdict}")
    return 0


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def main(
    argv: Sequence[str] | None = None,
    *,
    client_factory: Callable[[str, float], HarnessClient] = make_client,
    sandbox: HiddenTestRunner | None = None,
) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:  # argparse usage error (already printed)
        return 0 if e.code == 0 else 2
    commands: dict[str, Callable[[], int]] = {
        "items": lambda: _cmd_items(args, client_factory),
        "pin": lambda: _cmd_pin(args),
        "verify": lambda: _cmd_verify(args),
        "run": lambda: _cmd_run(args, client_factory, sandbox),
        "summarize": lambda: _cmd_summarize(args),
    }
    try:
        return commands[args.cmd]()
    # pydantic ValidationError is a ValueError; SuiteCError covers sizing failures.
    except (HarnessError, ValueError, OSError, SuiteCError) as e:
        sys.stderr.write(f"error: {scrub(str(e))}\n")
        _say(f"error {args.cmd}: input or consistency check failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
