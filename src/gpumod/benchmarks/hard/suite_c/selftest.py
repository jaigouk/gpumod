"""Offline selftest of suite C: sizing, decoy separation and scoring (gpumod-zuxw.6, E3b).

No server and no network: items are sized with :class:`CharRatioCounter`, and
:func:`run_item` is driven by two in-module fake clients. The oracle client
answers each question with its executed answer (must score 1.0); the decoy
client answers the first decoy answer (must score 0.0 with every
``qk_decoy_hit`` set).

Run as ``python -m gpumod.benchmarks.hard.suite_c.selftest [--tiers 64k,128k]
[--seeds 0,1]``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from typing import TYPE_CHECKING, Any, Final

from gpumod.benchmarks.hard.suite_c.generator import SuiteCError, generate_haystack
from gpumod.benchmarks.hard.suite_c.oracle import VerifiedHaystack, verify_haystack
from gpumod.benchmarks.hard.suite_c.run import SUB_QUESTIONS, run_item
from gpumod.benchmarks.hard.suite_c.sizing import TIERS, CharRatioCounter, fit_item, tier_tokens

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_CALL: Final = re.compile(r"`([\w.]+)\((-?\d+)\)`")


class SelftestError(Exception):
    """A selftest expectation did not hold."""


def _lookup(v: VerifiedHaystack, *, decoy: bool) -> dict[tuple[str, int], int]:
    h = v.haystack
    out: dict[tuple[str, int], int] = {}
    for chain, answer in zip(h.chains, v.answers, strict=True):
        target = f"{h.package}.{chain.module}.{chain.function}"
        out[(target, chain.arg)] = chain.decoy_answers[0] if decoy else answer
    return out


class _TableClient:
    """Parses the asked call out of the question and replies from a table."""

    def __init__(self, table: Mapping[tuple[str, int], int]) -> None:
        self._table = table

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        calls = _CALL.findall(prompt)
        if not calls:
            raise SelftestError("no call found in the question")
        target, arg = calls[-1]
        return f"Tracing the call.\nANSWER: {self._table[(target, int(arg))]}"


class _OracleClient(_TableClient):
    def __init__(self, v: VerifiedHaystack) -> None:
        super().__init__(_lookup(v, decoy=False))


class _DecoyClient(_TableClient):
    def __init__(self, v: VerifiedHaystack) -> None:
        super().__init__(_lookup(v, decoy=True))


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise SelftestError(message)


async def _one(seed: int, tier: str) -> dict[str, Any]:
    item = await fit_item(seed, tier, CharRatioCounter())
    budget = tier_tokens(tier)
    _check(item.sized_tokens <= budget, f"{seed}/{tier}: sized above the tier")
    v = verify_haystack(generate_haystack(seed, item.n_modules))
    for k, (chain, answer) in enumerate(zip(v.haystack.chains, v.answers, strict=True), 1):
        _check(answer not in chain.decoy_answers, f"{seed}/{tier}: q{k} decoy equals answer")
    good = await run_item(_OracleClient(v), item)
    _check(good.score == 1.0 and good.error is None, f"{seed}/{tier}: oracle scored {good.score}")
    bad = await run_item(_DecoyClient(v), item)
    _check(bad.score == 0.0, f"{seed}/{tier}: decoy scored {bad.score}")
    hits = [bad.meta[f"q{k}_decoy_hit"] for k in range(1, SUB_QUESTIONS + 1)]
    _check(all(hit is True for hit in hits), f"{seed}/{tier}: decoy hits {hits}")
    return {
        "haystack_seed": seed,
        "tier": tier,
        "n_modules": item.n_modules,
        "sized_tokens": item.sized_tokens,
        "fill": round(item.sized_tokens / budget, 4),
        "oracle_score": good.score,
        "decoy_score": bad.score,
    }


def _csv(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse(argv: Sequence[str] | None) -> tuple[list[int], list[str]]:
    parser = argparse.ArgumentParser(prog="python -m gpumod.benchmarks.hard.suite_c.selftest")
    parser.add_argument("--tiers", default=",".join(TIERS), help="comma-separated tier labels")
    parser.add_argument("--seeds", default="0,1", help="comma-separated haystack seeds")
    args = parser.parse_args(argv)
    tiers = _csv(args.tiers)
    for tier in tiers:
        tier_tokens(tier)
    return [int(s) for s in _csv(args.seeds)], tiers


async def _run(seeds: Sequence[int], tiers: Sequence[str]) -> None:
    for seed in seeds:
        for tier in tiers:
            sys.stdout.write(json.dumps(await _one(seed, tier), sort_keys=True) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selftest; 0 on success, 1 on any failure (printed)."""
    try:
        seeds, tiers = _parse(argv)
        _check(bool(seeds) and bool(tiers), "no seeds or no tiers given")
        asyncio.run(_run(seeds, tiers))
    except (SelftestError, SuiteCError, ValueError) as exc:
        sys.stdout.write(f"selftest FAILED: {type(exc).__name__}: {exc}\n")
        return 1
    sys.stdout.write("selftest ok\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
